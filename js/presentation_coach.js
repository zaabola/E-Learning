// ===== Presentation Coach Panel (`Models/PresentationCoach` — Module SO-PSA-01) =====
// Unified inside `[1] PRESENTATION TRAINING` alongside Model #8 Live Delivery (`OralCoach`).

const PresentationCoachPanel = (() => {
  function escHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtSec(t) {
    if (t == null || Number.isNaN(Number(t))) return '--:--';
    const v = Math.max(0, Math.round(Number(t)));
    return `${String(Math.floor(v / 60)).padStart(2, '0')}:${String(v % 60).padStart(2, '0')}`;
  }

  function buildCourseScript(courseTitle, concepts) {
    const title = String(courseTitle || 'Course Presentation').trim();
    const list = Array.isArray(concepts) ? concepts : [];
    if (!list.length) {
      return `1. Introduction\nToday I will present the core principles of ${title}.\n\n2. Key Mechanism\nOur system processes inputs step by step to make reliable predictions.\nFirst, raw data is normalized before feature extraction.\nSecond, a verification stage prevents unsupported claims.\n\n3. Conclusion\nIn conclusion, combining structured modeling with evidence checks improves reliability.`;
    }
    const lines = [`1. Introduction & Overview`];
    lines.push(`Today I will present the core concepts of ${title}.`);
    list.slice(0, 5).forEach((c, idx) => {
      const heading = String(c.title || c.short_title || `Concept ${idx + 1}`).trim();
      lines.push('');
      lines.push(`${idx + 2}. ${heading}`);
      const bullets = Array.isArray(c.summary_bullets) ? c.summary_bullets.filter(Boolean) : [];
      if (bullets.length) {
        bullets.slice(0, 2).forEach(b => lines.push(`- ${String(b).trim()}`));
      } else if (c.podcast_hint) {
        lines.push(`- ${String(c.podcast_hint).trim()}`);
      } else {
        lines.push(`- ${heading} forms a foundational building block in ${title}.`);
      }
    });
    lines.push('');
    lines.push(`${list.slice(0, 5).length + 2}. Conclusion`);
    lines.push(`In summary, each stage in ${title} builds progressively from core prerequisites to full synthesis.`);
    return lines.join('\n');
  }

  const MATCH_META = {
    equivalent: { label: 'COMMUNICATED', cls: 'eq' },
    partial: { label: 'PARTLY', cls: 'pt' },
    contradiction: { label: 'CONTRADICTED', cls: 'ct' },
    not_detected: { label: 'NOT DETECTED', cls: 'nd' },
    uncertain: { label: 'UNCERTAIN', cls: 'un' },
    additional: { label: 'ADDED', cls: 'ad' },
  };

  const PITCH_META = {
    covered: { label: 'COVERED', cls: 'eq' },
    partly: { label: 'PARTLY', cls: 'pt' },
    contradicted: { label: 'CONTRADICTED', cls: 'ct' },
    not_covered: { label: 'NOT COVERED', cls: 'nd' },
    uncertain: { label: 'UNCERTAIN', cls: 'un' },
  };

  const DIM_NAMES = {
    fluency: 'Fluency',
    grammar_accuracy: 'Grammar & Accuracy',
    vocabulary_range: 'Vocabulary & Range',
    coherence_organisation: 'Coherence & Organisation',
    pronunciation_intelligibility: 'Pronunciation (Teacher Review)',
  };

  function mount(containerEl, opts = {}) {
    const courseTitle = opts.courseTitle || 'General Presentation';
    const concepts = Array.isArray(opts.concepts) ? opts.concepts : [];
    const readFileAsDataUrl = opts.readFileAsDataUrl;
    const encodeWavBlob = opts.encodeWavBlob;
    const downsampleToInt16 = opts.downsampleToInt16;

    let statusInfo = null;
    let scriptText = '';
    let scriptFileB64 = null;
    let scriptFileName = '';
    let titleVal = courseTitle;
    let focusVal = 'auto';
    let toneVal = 'neutral';
    let useAudioLm = false;

    let audioB64 = null;
    let audioName = '';
    let audioObjUrl = null;
    let captureMode = 'upload';
    let durationS = 0;
    let transcriptHint = '';
    let liveSummary = null;

    let busy = false;
    let sessionId = null;
    let result = null;
    let activeTab = 'report';
    let inputExpanded = true;
    const stats = { runs: 0, xp: 0 };

    // Standalone mic recorder for PSA (when recording directly inside View [B])
    let recActive = false;
    let recStream = null;
    let recCtx = null;
    let recNode = null;
    let recGain = null;
    let recChunks = [];
    let recLen = 0;
    let recTimer = null;
    let recStartT = 0;
    let recSpeech = null;

    containerEl.innerHTML = `
      <div class="psa-wrap">
        <div class="psa-top-bar" id="psa-top-bar">
          <div style="display:flex;align-items:center;gap:6px;min-width:0;flex:1">
            <button type="button" class="ai-btn-mini" id="psa-toggle-inp-btn">HIDE INPUT</button>
            <span class="psa-live-pill" id="psa-live-pill" style="display:none"></span>
            <span class="psa-status-txt" id="psa-top-status">Load or paste your script, then analyze a live take or audio upload.</span>
          </div>
          <div style="display:flex;align-items:center;gap:5px">
            <audio id="psa-audio-player" controls class="psa-audio-mini" style="display:none"></audio>
            <button type="button" class="ai-btn-mini off" id="psa-delete-btn" style="display:none">DELETE REC</button>
          </div>
        </div>

        <div class="psa-input-grid" id="psa-input-grid">
          <div class="psa-card">
            <div class="psa-card-head">
              <span>1. PREPARED SCRIPT (MIN 3 IDEAS)</span>
              <div style="display:flex;gap:4px;flex-wrap:wrap">
                <button type="button" class="ov-file-label" id="psa-load-course-btn">LOAD COURSE</button>
                <label class="ov-file-label">UPLOAD<input type="file" id="psa-script-file" accept=".txt,.md,.docx,.pdf" style="display:none"></label>
                <button type="button" class="ov-file-label" id="psa-clear-script-btn">CLEAR</button>
              </div>
            </div>
            <textarea id="psa-script-ta" class="psa-textarea" placeholder="Paste your presentation script or click LOAD COURSE... (supports headings, bullet lists &amp; Pitch Mode)"></textarea>
            <div class="psa-opts-row">
              <input type="text" id="psa-title-inp" class="ov-input" style="flex:1;min-width:95px" placeholder="Topic (helps 'it')" value="${escHtml(courseTitle)}">
              <select id="psa-focus-sel" class="ov-input" title="Full talk vs short Pitch summary">
                <option value="auto" selected>Focus: Auto</option>
                <option value="full">Focus: Full</option>
                <option value="pitch">Focus: Pitch</option>
              </select>
              <select id="psa-tone-sel" class="ov-input">
                <option value="neutral" selected>Tone: Neutral</option>
                <option value="playful">Tone: Playful</option>
              </select>
              <label class="psa-chk-lbl" id="psa-voxtral-wrap" title="Optional Voxtral-Mini-3B audio model check">
                <input type="checkbox" id="psa-voxtral-chk" disabled> Audio-LM
              </label>
            </div>
          </div>

          <div class="psa-card">
            <div class="psa-card-head">
              <span>2. SPOKEN PRESENTATION AUDIO</span>
              <label class="ov-file-label">UPLOAD AUDIO<input type="file" id="psa-audio-file" accept=".wav,.mp3,.m4a,.flac,.ogg,.webm,.aac,.mp4" style="display:none"></label>
            </div>
            <div class="psa-rec-row">
              <button type="button" class="ov-rec-btn" id="psa-rec-btn">RECORD MIC (NO CAM)</button>
              <span class="psa-status-txt" id="psa-audio-status">Record mic, upload file, or finish a Live Delivery take.</span>
            </div>
            <div class="psa-hint-box" id="psa-hint-box">
              Meaning check compares your script &amp; speech by semantics (Whisper + MiniLM + DeBERTa NLI), detects Pitch summaries per section, and builds timestamped Fluency, Grammar &amp; Vocabulary evidence.
            </div>
            <div class="psa-run-row">
              <button type="button" class="ai-btn-primary" style="padding:5px 10px;font-size:7.5px" id="psa-run-btn" disabled>ANALYSE PRESENTATION</button>
              <div class="ov-prog-track"><div class="ov-prog-fill" id="psa-prog-fill" style="width:0%"></div></div>
            </div>
            <div class="psa-status-txt" id="psa-prog-step">Ready. Minimum 10s audio &amp; 30 spoken words.</div>
          </div>
        </div>

        <div class="psa-results-wrap" id="psa-results-wrap" style="display:none">
          <div class="psa-tabs-row" id="psa-tabs-row">
            <button type="button" class="psa-tab-btn active" data-tab="report">REPORT</button>
            <button type="button" class="psa-tab-btn" data-tab="match">SCRIPT MATCH</button>
            <button type="button" class="psa-tab-btn" data-tab="speaking">SPEAKING</button>
            <button type="button" class="psa-tab-btn" data-tab="transcript">TRANSCRIPT</button>
            <button type="button" class="psa-tab-btn" data-tab="details">DETAILS</button>
          </div>
          <div class="psa-tab-body" id="psa-tab-body"></div>
        </div>
      </div>
    `;

    const toggleInpBtn = containerEl.querySelector('#psa-toggle-inp-btn');
    const livePill = containerEl.querySelector('#psa-live-pill');
    const topStatus = containerEl.querySelector('#psa-top-status');
    const audioPlayer = containerEl.querySelector('#psa-audio-player');
    const deleteBtn = containerEl.querySelector('#psa-delete-btn');
    const inputGrid = containerEl.querySelector('#psa-input-grid');

    const loadCourseBtn = containerEl.querySelector('#psa-load-course-btn');
    const scriptFileInp = containerEl.querySelector('#psa-script-file');
    const clearScriptBtn = containerEl.querySelector('#psa-clear-script-btn');
    const scriptTa = containerEl.querySelector('#psa-script-ta');
    const titleInp = containerEl.querySelector('#psa-title-inp');
    const focusSel = containerEl.querySelector('#psa-focus-sel');
    const toneSel = containerEl.querySelector('#psa-tone-sel');
    const voxtralChk = containerEl.querySelector('#psa-voxtral-chk');
    const voxtralWrap = containerEl.querySelector('#psa-voxtral-wrap');

    const audioFileInp = containerEl.querySelector('#psa-audio-file');
    const recBtn = containerEl.querySelector('#psa-rec-btn');
    const audioStatus = containerEl.querySelector('#psa-audio-status');
    const runBtn = containerEl.querySelector('#psa-run-btn');
    const progFill = containerEl.querySelector('#psa-prog-fill');
    const progStep = containerEl.querySelector('#psa-prog-step');

    const resultsWrap = containerEl.querySelector('#psa-results-wrap');
    const tabBtns = Array.from(containerEl.querySelectorAll('.psa-tab-btn'));
    const tabBody = containerEl.querySelector('#psa-tab-body');

    function playSfx(name) {
      if (typeof Sfx !== 'undefined' && Sfx[name]) Sfx[name]();
    }

    function refreshRunButton() {
      const hasScr = !!(scriptTa.value.trim() || scriptFileB64);
      const hasAud = !!audioB64;
      runBtn.disabled = busy || !hasScr || !hasAud;
      if (liveSummary) {
        const ec = liveSummary.eye_contact_pct != null ? `${Math.round(liveSummary.eye_contact_pct)}% Eye` : 'Live Cam';
        const pace = liveSummary.pace_wpm != null ? `${Math.round(liveSummary.pace_wpm)}wpm` : '--wpm';
        livePill.textContent = `LIVE TAKE: ${ec} · ${pace}`;
        livePill.style.display = 'inline-block';
      } else {
        livePill.style.display = 'none';
      }
      deleteBtn.style.display = (audioB64 || sessionId) ? 'inline-block' : 'none';
    }

    function setInputExpanded(flag) {
      inputExpanded = !!flag;
      inputGrid.style.display = inputExpanded ? '' : 'none';
      toggleInpBtn.textContent = inputExpanded ? 'HIDE INPUT' : 'EDIT SCRIPT / AUDIO';
    }

    function setAudioSource(url, name, b64, mode, dur = 0) {
      if (audioObjUrl && audioObjUrl.startsWith('blob:') && audioObjUrl !== url) {
        try { URL.revokeObjectURL(audioObjUrl); } catch (e) { /* ignore */ }
      }
      audioObjUrl = url || null;
      audioName = name || 'recording.wav';
      audioB64 = b64 || null;
      captureMode = mode || 'upload';
      durationS = Number(dur || 0);
      if (audioObjUrl) {
        audioPlayer.src = audioObjUrl;
        audioPlayer.style.display = 'inline-block';
      } else {
        audioPlayer.removeAttribute('src');
        audioPlayer.style.display = 'none';
      }
      refreshRunButton();
    }

    function jumpToAudio(sec) {
      if (!audioPlayer || !audioPlayer.src) return;
      try {
        audioPlayer.currentTime = Math.max(0, Number(sec || 0) - 0.15);
        audioPlayer.play().catch(() => {});
        playSfx('cursor');
      } catch (e) { /* ignore */ }
    }

    function listenBtnHtml(sec) {
      if (sec == null) return '';
      return `<button type="button" class="psa-jump-btn" data-jump="${Number(sec)}">&#9654; ${fmtSec(sec)}</button>`;
    }

    function renderResult() {
      if (!result) {
        resultsWrap.style.display = 'none';
        return;
      }
      resultsWrap.style.display = 'flex';
      tabBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === activeTab));

      if (result.error) {
        tabBody.innerHTML = `<div class="psa-warn-card"><b>ANALYSIS ERROR:</b> ${escHtml(result.error)}</div>`;
        return;
      }

      if (result.status === 'insufficient') {
        const warns = Array.isArray(result.warnings) ? result.warnings : ['Input could not be analysed reliably.'];
        tabBody.innerHTML = `
          <div class="psa-warn-card">
            <div style="font-family:var(--px-font);font-size:8px;color:#ffb4b4;margin-bottom:6px">RECORDING / SCRIPT NOT ANALYSED (INSUFFICIENT)</div>
            ${warns.map(w => `<div style="margin-bottom:4px">&bull; ${escHtml(w)}</div>`).join('')}
            <div style="margin-top:6px;color:#b8d0e8;font-size:13.5px">No rubric bands were invented. Click <b>EDIT SCRIPT / AUDIO</b> above to provide a longer recording or fuller script.</div>
          </div>`;
        return;
      }

      if (activeTab === 'report') renderReportTab();
      else if (activeTab === 'match') renderMatchTab();
      else if (activeTab === 'speaking') renderSpeakingTab();
      else if (activeTab === 'transcript') renderTranscriptTab();
      else renderDetailsTab();

      tabBody.querySelectorAll('[data-jump]').forEach(btn => {
        btn.onclick = () => jumpToAudio(parseFloat(btn.dataset.jump));
      });
    }

    function renderReportTab() {
      const rep = result.report;
      const adh = result.adherence || {};
      const dims = Array.isArray(result.dimensions) ? result.dimensions : [];
      const evMap = Object.fromEntries((result.evidence || []).map(e => [e.id, e]));
      if (!rep) {
        tabBody.innerHTML = '<div class="psa-note-line">No report generated for this run.</div>';
        return;
      }
      const focus = result.focus;
      const focusBadge = focus
        ? `<span class="psa-pill ${focus.mode === 'pitch' ? 'pt' : 'eq'}">${focus.mode === 'pitch' ? 'PITCH MODE' : 'FULL TALK'} (${escHtml(focus.chosen_by)})</span>`
        : '';

      const strengthsHtml = (rep.strengths || []).length
        ? rep.strengths.map(s => `<div class="psa-bullet">&bull; ${escHtml(s.text)} <span class="psa-id-tags">${escHtml((s.evidence_ids || []).join(', '))}</span></div>`).join('')
        : '<div class="psa-bullet">Not enough reliable evidence to highlight specific strengths yet.</div>';

      const imprHtml = (rep.improvements || []).length
        ? rep.improvements.map(m => {
            const firstEv = (m.evidence_ids || []).map(id => evMap[id]).find(e => e && e.start != null);
            return `<div class="psa-impr-card">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px">
                <div style="font-weight:bold;color:#ffd888">${escHtml(m.issue)}</div>
                <div>${firstEv ? listenBtnHtml(firstEv.start) : ''} <span class="psa-id-tags">${escHtml((m.evidence_ids || []).join(', '))}</span></div>
              </div>
              ${m.example ? `<div class="psa-excerpt">&ldquo;${escHtml(m.example)}&rdquo;</div>` : ''}
              <div style="color:#b8d0e8;margin-top:2px"><b>Why:</b> ${escHtml(m.why_it_matters)}</div>
              <div style="color:#9cf5b4;margin-top:2px"><b>Try this:</b> ${escHtml(m.hint)}</div>
            </div>`;
          }).join('')
        : '<div class="psa-bullet">No priority improvements flagged in the current evidence.</div>';

      const rubricRows = dims.map(d => {
        const bTxt = d.band != null ? `${d.band}/4 (${escHtml(d.band_label || '')})` : 'not assessed';
        const rCls = d.reliability === 'sufficient' ? 'eq' : (d.reliability === 'limited' ? 'pt' : 'nd');
        return `<tr>
          <td>${escHtml(DIM_NAMES[d.dimension] || d.dimension)}</td>
          <td>${bTxt}</td>
          <td><span class="psa-pill ${rCls}">${escHtml(String(d.reliability || '').toUpperCase())}</span></td>
        </tr>`;
      }).join('');

      tabBody.innerHTML = `
        <div class="psa-report-head">
          <div style="font-family:var(--px-font);font-size:8.5px;color:#f8d048;line-height:1.4">${escHtml(rep.headline)}</div>
          <div>${focusBadge}</div>
        </div>
        <div class="psa-section-box">
          <div><b>Script Comparison:</b> ${escHtml((rep.script_comparison && rep.script_comparison.text) || adh.adherence_label || '')}</div>
          <div class="psa-muted-note">${escHtml((result.pitch && result.pitch.framing_note) || adh.framing_note || '')}</div>
        </div>
        ${liveSummary ? `<div class="psa-section-box" style="border-color:#58b8f8">
          <b>Live Delivery (Cam + Mic):</b> Eye Contact ${liveSummary.eye_contact_pct != null ? Math.round(liveSummary.eye_contact_pct) + '%' : '--'} &bull; Pace ${liveSummary.pace_wpm != null ? Math.round(liveSummary.pace_wpm) + ' wpm' : '--'} &bull; Fillers ${liveSummary.fillers_per_min != null ? Number(liveSummary.fillers_per_min).toFixed(1) + '/m' : '--'} &bull; Level ${liveSummary.level || 1}
        </div>` : ''}
        <div class="psa-subhead">WHAT WENT WELL</div>
        ${strengthsHtml}
        <div class="psa-subhead">NEXT IMPROVEMENTS (MAX 3)</div>
        ${imprHtml}
        <div class="psa-challenge-box">
          <div><b>MINI CHALLENGE:</b> ${escHtml(rep.mini_challenge)}</div>
          <div style="color:#a8e6c8;margin-top:3px">${escHtml(rep.encouragement)}</div>
          ${rep.joke ? `<div style="color:#ffe28a;margin-top:3px;font-style:italic">${escHtml(rep.joke)}</div>` : ''}
        </div>
        ${dims.length ? `<div class="psa-subhead">SPEAKING PROFILE (PROJECT RUBRIC — NOT CALIBRATED CEFR)</div>
          <table class="psa-table"><thead><tr><th>Dimension</th><th>Band (1-4)</th><th>Reliability</th></tr></thead><tbody>${rubricRows}</tbody></table>` : ''}
        ${(rep.limitations || []).length ? `<div class="psa-subhead">LIMITATIONS</div>${rep.limitations.map(l => `<div class="psa-muted-note">&bull; ${escHtml(l)}</div>`).join('')}` : ''}
      `;
    }

    function renderMatchTab() {
      const ideas = Array.isArray(result.script_ideas) ? result.script_ideas : [];
      const spokenMap = Object.fromEntries((result.spoken_ideas || []).map(u => [u.id, u]));
      const matchByScript = Object.fromEntries((result.matches || []).filter(m => m.script_id).map(m => [m.script_id, m]));
      const audioMap = Object.fromEntries((result.audio_judgements || []).map(a => [a.script_id, a]));
      const additional = (result.matches || []).filter(m => !m.script_id && m.label === 'additional');

      let html = '';
      if (result.pitch && Array.isArray(result.pitch.sections)) {
        html += `<div class="psa-section-box" style="border-color:#f0c048">
          <div style="font-weight:bold;color:#ffe082">${escHtml(result.pitch.label)} (${result.pitch.covered}/${result.pitch.n_sections} sections)</div>
          <div class="psa-muted-note">${escHtml(result.pitch.framing_note)}</div>
          <div class="psa-pitch-grid">${result.pitch.sections.map(s => {
            const pm = PITCH_META[s.status] || PITCH_META.not_covered;
            return `<div class="psa-pitch-chip"><span class="psa-pill ${pm.cls}">${pm.label}</span> <span>${escHtml(s.title)}</span></div>`;
          }).join('')}</div>
        </div>`;
      }

      if (result.crossmodal) {
        const cm = result.crossmodal;
        const ag = cm.agreement_rate != null ? `${cm.n_agree}/${cm.n_checked} agree` : 'N/A';
        html += `<div class="psa-muted-note" style="margin-bottom:5px">Audio-LM (${escHtml(cm.audio_model_id)}) + Transcript fusion (${escHtml(cm.fusion_rule)}): ${ag}</div>`;
      }

      html += ideas.map(u => {
        if (u.idea_type === 'heading' || Number(u.weight) === 0) {
          return `<div class="psa-sec-heading">${escHtml(u.text)}</div>`;
        }
        const m = matchByScript[u.id] || { label: 'not_detected', spoken_ids: [], rationale: '' };
        const meta = MATCH_META[m.label] || MATCH_META.not_detected;
        const spList = (m.spoken_ids || []).map(id => spokenMap[id]).filter(Boolean);
        const spText = spList.map(x => x.text).join(' ');
        const spTime = spList.length && spList[0].start != null ? spList[0].start : null;
        const aj = audioMap[u.id];
        return `<div class="psa-match-row">
          <div class="psa-match-top">
            <span><b>${escHtml(u.id)}</b> &nbsp;<span class="psa-pill ${meta.cls}">${meta.label}</span>${aj ? ` <span class="psa-pill un">AUDIO-LM: ${escHtml(aj.label.toUpperCase())}</span>` : ''}</span>
            <span>${spTime != null ? listenBtnHtml(spTime) : ''}</span>
          </div>
          <div style="color:#edf4fc">${escHtml(u.text)}</div>
          ${spText ? `<div class="psa-excerpt">&ldquo;${escHtml(spText)}&rdquo;</div>` : `<div class="psa-muted-note">${escHtml(m.rationale || '')}</div>`}
        </div>`;
      }).join('');

      if (additional.length) {
        html += `<div class="psa-subhead">NEW / ADDITIONAL SPOKEN IDEAS (${additional.length})</div>`;
        html += additional.map(a => {
          const spList = (a.spoken_ids || []).map(id => spokenMap[id]).filter(Boolean);
          const txt = spList.map(x => x.text).join(' ');
          const tm = spList.length && spList[0].start != null ? spList[0].start : null;
          return `<div class="psa-match-row">
            <div class="psa-match-top"><span class="psa-pill ad">ADDED</span><span>${tm != null ? listenBtnHtml(tm) : ''}</span></div>
            <div style="color:#d6e8fc">&ldquo;${escHtml(txt)}&rdquo;</div>
          </div>`;
        }).join('');
      }
      tabBody.innerHTML = html || '<div class="psa-muted-note">No script ideas found.</div>';
    }

    function renderSpeakingTab() {
      const dims = Array.isArray(result.dimensions) ? result.dimensions : [];
      const evs = Array.isArray(result.evidence) ? result.evidence : [];
      let html = dims.map(d => {
        const bTxt = d.band != null ? `Band ${d.band}/4 (${escHtml(d.band_label || '')})` : 'Not assessed';
        const rCls = d.reliability === 'sufficient' ? 'eq' : (d.reliability === 'limited' ? 'pt' : 'nd');
        const evList = evs.filter(e => e.dimension === d.dimension);
        return `<div class="psa-match-row">
          <div class="psa-match-top">
            <span style="font-weight:bold;color:#8cc8ff">${escHtml(DIM_NAMES[d.dimension] || d.dimension)}</span>
            <span><span class="psa-pill ${rCls}">${escHtml(bTxt)} · ${escHtml(String(d.reliability || '').toUpperCase())}</span></span>
          </div>
          ${(d.notes || []).map(n => `<div class="psa-muted-note">${escHtml(n)}</div>`).join('')}
          ${evList.map(e => `
            <div class="psa-ev-item">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
                <span><b>[${escHtml(e.id)}]</b> ${escHtml(e.description)}${e.value != null ? ` (<b>${escHtml(e.value)} ${escHtml(e.unit || '')}</b>)` : ''}</span>
                <span>
                  ${e.human_review ? '<span class="psa-pill pt">TEACHER REVIEW</span> ' : ''}
                  ${(!e.observed || e.uncertain) ? '<span class="psa-pill un">POSSIBLE</span> ' : ''}
                  ${e.start != null ? listenBtnHtml(e.start) : ''}
                </span>
              </div>
              ${e.excerpt ? `<div class="psa-excerpt">&ldquo;${escHtml(e.excerpt)}&rdquo;</div>` : ''}
            </div>
          `).join('')}
        </div>`;
      }).join('');
      tabBody.innerHTML = html || '<div class="psa-muted-note">No speaking evidence recorded.</div>';
    }

    function renderTranscriptTab() {
      const trText = (result.transcript && result.transcript.text) || transcriptHint || '';
      const curFocus = (result.focus && result.focus.chosen_by === 'user') ? result.focus.mode : focusVal;
      tabBody.innerHTML = `
        <div class="psa-section-box">
          <div style="font-weight:bold;margin-bottom:4px">Correct any speech-recognition mistakes below, then re-run (fast cached audio):</div>
          <textarea id="psa-tr-edit-ta" class="psa-textarea" style="min-height:110px">${escHtml(trText)}</textarea>
          <div class="psa-opts-row" style="margin-top:6px">
            <select id="psa-tr-focus" class="ov-input">
              <option value="auto" ${curFocus === 'auto' ? 'selected' : ''}>Focus: Auto</option>
              <option value="full" ${curFocus === 'full' ? 'selected' : ''}>Focus: Full Talk</option>
              <option value="pitch" ${curFocus === 'pitch' ? 'selected' : ''}>Focus: Pitch Mode</option>
            </select>
            <select id="psa-tr-tone" class="ov-input">
              <option value="neutral" ${toneVal === 'neutral' ? 'selected' : ''}>Tone: Neutral</option>
              <option value="playful" ${toneVal === 'playful' ? 'selected' : ''}>Tone: Playful</option>
            </select>
            <button type="button" class="ai-btn-primary" style="padding:5px 10px;font-size:7.5px" id="psa-rerun-btn" ${busy ? 'disabled' : ''}>RE-ANALYSE TRANSCRIPT</button>
          </div>
        </div>`;
      const rerunBtn = tabBody.querySelector('#psa-rerun-btn');
      const editTa = tabBody.querySelector('#psa-tr-edit-ta');
      const trFocus = tabBody.querySelector('#psa-tr-focus');
      const trTone = tabBody.querySelector('#psa-tr-tone');
      if (rerunBtn) {
        rerunBtn.onclick = async () => {
          if (busy || !sessionId) return;
          busy = true;
          rerunBtn.disabled = true;
          focusVal = trFocus.value;
          toneVal = trTone.value;
          focusSel.value = focusVal;
          toneSel.value = toneVal;
          progFill.style.width = '18%';
          progStep.textContent = 'Re-running comparison on edited transcript...';
          playSfx('select');
          const out = await AITutor.psaRerun({
            session_id: sessionId,
            corrected_transcript: editTa.value.trim(),
            script_text: scriptTa.value,
            title: titleInp.value.trim(),
            focus: focusVal,
            tone: toneVal,
            use_audio_lm: !!(voxtralChk && voxtralChk.checked),
          }, (pct, msg) => {
            progFill.style.width = `${Math.max(10, Math.min(100, Number(pct) || 20))}%`;
            progStep.textContent = msg || 'Re-analysing...';
          });
          busy = false;
          handleNewResult(out);
        };
      }
    }

    function renderDetailsTab() {
      const models = result.models || {};
      const timings = result.timings_s || {};
      const audioMeta = result.audio || {};
      const warns = Array.isArray(result.warnings) ? result.warnings : [];
      const notes = Array.isArray(result.notes) ? result.notes : [];
      tabBody.innerHTML = `
        <div class="psa-section-box">
          <div><b>Engine:</b> ${escHtml(result.engine_mode || 'psa')} &bull; <b>Session:</b> ${escHtml(result.session_id || '')}</div>
          <div><b>Duration:</b> ${escHtml(audioMeta.duration_s != null ? audioMeta.duration_s + 's' : '--')} &bull; <b>Speech ratio:</b> ${escHtml(audioMeta.speech_ratio != null ? Math.round(audioMeta.speech_ratio * 100) + '%' : '--')} &bull; <b>Level:</b> ${escHtml(audioMeta.rms_dbfs != null ? audioMeta.rms_dbfs + ' dBFS' : '--')}</div>
        </div>
        <div class="psa-subhead">MODELS</div>
        <div class="psa-muted-note">${Object.entries(models).map(([k, v]) => `<b>${escHtml(k)}:</b> ${escHtml(v)}`).join(' &nbsp;|&nbsp; ')}</div>
        <div class="psa-subhead">TIMINGS (SECONDS)</div>
        <div class="psa-muted-note">${Object.entries(timings).map(([k, v]) => `${escHtml(k)}=${escHtml(v)}s`).join(' · ')}</div>
        ${warns.length ? `<div class="psa-subhead">WARNINGS</div>${warns.map(w => `<div class="psa-muted-note" style="color:#ffd080">&bull; ${escHtml(w)}</div>`).join('')}` : ''}
        ${notes.length ? `<div class="psa-subhead">NOTES</div>${notes.map(n => `<div class="psa-muted-note">&bull; ${escHtml(n)}</div>`).join('')}` : ''}
      `;
    }

    function handleNewResult(out) {
      if (!out || out.error) {
        result = out || { error: 'Unknown error.' };
        progFill.style.width = '0%';
        progStep.textContent = result.error || 'Analysis failed.';
        playSfx('statDown');
        renderResult();
        refreshRunButton();
        return;
      }
      result = out;
      if (out.session_id) sessionId = out.session_id;
      if (out.audio_url) {
        const curSrc = audioPlayer.getAttribute('src') || '';
        if (!curSrc.startsWith('blob:')) {
          audioPlayer.src = out.audio_url;
          audioPlayer.style.display = 'inline-block';
        }
      }
      progFill.style.width = '100%';
      progStep.textContent = out.status === 'insufficient' ? 'Check inputs & try again.' : 'Analysis complete!';
      if (out.status === 'insufficient') {
        playSfx('statDown');
      } else {
        stats.runs += 1;
        const eqCnt = Number((out.adherence && out.adherence.label_counts && out.adherence.label_counts.equivalent) || 0);
        const earned = 25 + eqCnt * 12;
        stats.xp += earned;
        playSfx('heal');
        setInputExpanded(false);
        activeTab = 'report';
        if (opts.onResultStats) opts.onResultStats({ ...stats, last_xp: earned });
      }
      refreshRunButton();
      renderResult();
    }

    async function runAnalysis() {
      const hasScr = !!(scriptTa.value.trim() || scriptFileB64);
      if (busy || !hasScr || !audioB64) return;
      if (recActive) await stopRecording(false);
      busy = true;
      refreshRunButton();
      progFill.style.width = '8%';
      progStep.textContent = 'Uploading script & speech audio...';
      playSfx('select');

      const out = await AITutor.psaAnalyze({
        script_text: scriptTa.value,
        script_file_b64: (!scriptTa.value.trim() && scriptFileB64) ? scriptFileB64 : null,
        script_filename: scriptFileName || null,
        title: titleInp.value.trim(),
        audio_b64: audioB64,
        audio_filename: audioName || 'recording.wav',
        capture_mode: captureMode,
        focus: focusSel.value,
        tone: toneSel.value,
        use_audio_lm: !!(voxtralChk && voxtralChk.checked),
        transcript_hint: transcriptHint || '',
        duration_s: durationS || 0,
        live_delivery_summary: liveSummary || null,
      }, (pct, msg) => {
        progFill.style.width = `${Math.max(8, Math.min(100, Number(pct) || 12))}%`;
        progStep.textContent = msg || 'Analysing presentation...';
      });
      busy = false;
      handleNewResult(out);
    }

    async function stopRecording(cancelOnly = false) {
      if (!recActive && !recStream) return;
      recActive = false;
      recBtn.classList.remove('recording');
      recBtn.textContent = 'RECORD MIC (NO CAM)';
      if (recTimer) { clearInterval(recTimer); recTimer = null; }
      if (recSpeech) {
        const sr = recSpeech;
        recSpeech = null;
        try { sr.stop(); } catch (e) { /* ignore */ }
      }
      if (recNode) { try { recNode.disconnect(); } catch (e) { /* ignore */ } recNode = null; }
      if (recGain) { try { recGain.disconnect(); } catch (e) { /* ignore */ } recGain = null; }
      if (recCtx) { try { await recCtx.close(); } catch (e) { /* ignore */ } recCtx = null; }
      if (recStream) {
        recStream.getTracks().forEach(t => t.stop());
        recStream = null;
      }
      if (!cancelOnly && recLen > 0 && encodeWavBlob && readFileAsDataUrl) {
        const blob = encodeWavBlob(recChunks, recLen, 16000);
        const url = URL.createObjectURL(blob);
        const b64 = await readFileAsDataUrl(blob);
        const sec = recLen / 16000;
        liveSummary = null;
        setAudioSource(url, 'psa_mic_recording.wav', b64, 'microphone', sec);
        audioStatus.textContent = `Recorded ${sec.toFixed(1)}s WAV (ready to analyse)`;
      }
      recChunks = [];
      recLen = 0;
      refreshRunButton();
    }

    async function startRecording() {
      if (busy) return;
      if (opts.onRequireMicPause) await opts.onRequireMicPause();
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        audioStatus.textContent = 'Microphone access requires localhost or HTTPS.';
        return;
      }
      try {
        recChunks = [];
        recLen = 0;
        transcriptHint = '';
        recStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
        const AC = window.AudioContext || window.webkitAudioContext;
        recCtx = new AC();
        const src = recCtx.createMediaStreamSource(recStream);
        recNode = recCtx.createScriptProcessor(4096, 1, 1);
        recGain = recCtx.createGain();
        recGain.gain.value = 0;
        recNode.onaudioprocess = (ev) => {
          if (!recActive) return;
          const inp = ev.inputBuffer.getChannelData(0);
          const pcm = downsampleToInt16(inp, recCtx.sampleRate, 16000);
          if (recLen < 16000 * 600) {
            recChunks.push(pcm);
            recLen += pcm.length;
          }
        };
        src.connect(recNode);
        recNode.connect(recGain);
        recGain.connect(recCtx.destination);
        recActive = true;
        recStartT = performance.now();
        recBtn.classList.add('recording');
        recBtn.textContent = 'STOP RECORDING';
        recTimer = setInterval(() => {
          const s = Math.floor((performance.now() - recStartT) / 1000);
          audioStatus.textContent = `Recording ${fmtSec(s)}... (speak at least 10s)`;
        }, 250);

        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (SR) {
          try {
            recSpeech = new SR();
            recSpeech.continuous = true;
            recSpeech.interimResults = true;
            recSpeech.lang = 'en-US';
            recSpeech.onresult = (ev) => {
              let full = '';
              for (let i = 0; i < ev.results.length; i++) full += ev.results[i][0].transcript + ' ';
              transcriptHint = full.trim();
            };
            recSpeech.onerror = () => {};
            recSpeech.start();
          } catch (e) { recSpeech = null; }
        }
        playSfx('select');
      } catch (err) {
        audioStatus.textContent = `Mic denied (${(err && err.name) || 'error'}).`;
        await stopRecording(true);
      }
    }

    // Wire events
    toggleInpBtn.onclick = () => { playSfx('cursor'); setInputExpanded(!inputExpanded); };
    loadCourseBtn.onclick = () => {
      scriptText = buildCourseScript(courseTitle, concepts);
      scriptTa.value = scriptText;
      scriptFileB64 = null;
      scriptFileName = '';
      playSfx('select');
      topStatus.textContent = `Loaded structured script for "${courseTitle}".`;
      refreshRunButton();
    };
    clearScriptBtn.onclick = () => {
      scriptText = '';
      scriptTa.value = '';
      scriptFileB64 = null;
      scriptFileName = '';
      playSfx('cancel');
      refreshRunButton();
    };
    scriptTa.oninput = () => {
      scriptText = scriptTa.value;
      scriptFileB64 = null;
      refreshRunButton();
    };
    scriptFileInp.onchange = async () => {
      const f = scriptFileInp.files && scriptFileInp.files[0];
      if (!f || !readFileAsDataUrl) return;
      scriptFileName = f.name;
      if (/\.(txt|md)$/i.test(f.name)) {
        const txt = await f.text();
        scriptTa.value = txt;
        scriptText = txt;
        scriptFileB64 = null;
      } else {
        scriptFileB64 = await readFileAsDataUrl(f);
        scriptTa.value = '';
        topStatus.textContent = `Attached script file: ${f.name}`;
      }
      playSfx('cursor');
      refreshRunButton();
    };
    audioFileInp.onchange = async () => {
      const f = audioFileInp.files && audioFileInp.files[0];
      if (!f || !readFileAsDataUrl) return;
      if (recActive) await stopRecording(true);
      liveSummary = null;
      transcriptHint = '';
      const url = URL.createObjectURL(f);
      const b64 = await readFileAsDataUrl(f);
      setAudioSource(url, f.name, b64, 'upload', 0);
      audioStatus.textContent = `Loaded audio: ${f.name}`;
      playSfx('cursor');
    };
    recBtn.onclick = async () => {
      if (recActive) await stopRecording(false);
      else await startRecording();
    };
    runBtn.onclick = runAnalysis;
    deleteBtn.onclick = async () => {
      if (sessionId) await AITutor.psaDelete(sessionId);
      sessionId = null;
      result = null;
      liveSummary = null;
      transcriptHint = '';
      setAudioSource(null, '', null, 'upload', 0);
      audioStatus.textContent = 'Recording deleted from disk & browser memory.';
      resultsWrap.style.display = 'none';
      setInputExpanded(true);
      playSfx('cancel');
    };
    tabBtns.forEach(btn => {
      btn.onclick = () => {
        activeTab = btn.dataset.tab;
        playSfx('cursor');
        renderResult();
      };
    });

    (async () => {
      if (typeof AITutor !== 'undefined' && AITutor.psaStatus) {
        statusInfo = await AITutor.psaStatus();
        if (statusInfo) {
          topStatus.textContent = statusInfo.mode_label || 'PSA Ready';
          if (voxtralChk && statusInfo.voxtral_ready) {
            voxtralChk.disabled = false;
            voxtralWrap.title = 'Run Voxtral-Mini-3B audio model alongside Whisper + NLI';
          } else if (voxtralWrap) {
            voxtralWrap.title = 'Voxtral GGUF unavailable (using fast Whisper + MiniLM + DeBERTa NLI)';
          }
          if (opts.onStatusLabel && statusInfo.mode_label) {
            opts.onStatusLabel(statusInfo.mode_label);
          }
        }
      }
    })();

    return {
      async attachLiveTake(wavBlob, durSec, liveObj, hintText = '', autoRun = false) {
        if (!wavBlob || !readFileAsDataUrl) return;
        if (recActive) await stopRecording(true);
        const url = URL.createObjectURL(wavBlob);
        const b64 = await readFileAsDataUrl(wavBlob);
        liveSummary = liveObj || null;
        transcriptHint = String(hintText || '').trim();
        setAudioSource(url, 'live_presentation_take.wav', b64, 'microphone', durSec);
        audioStatus.textContent = `Live Take captured (${Number(durSec || 0).toFixed(1)}s WAV)`;
        if (autoRun && (scriptTa.value.trim() || scriptFileB64)) {
          await runAnalysis();
        } else if (!(scriptTa.value.trim() || scriptFileB64)) {
          setInputExpanded(true);
          topStatus.textContent = 'Live audio attached! Paste a script or click LOAD COURSE, then click ANALYSE PRESENTATION.';
        }
      },
      loadCourseScriptIfEmpty() {
        if (!(scriptTa.value.trim() || scriptFileB64)) {
          loadCourseBtn.click();
        }
      },
      hasScript() {
        return !!(scriptTa.value.trim() || scriptFileB64);
      },
      getScriptPreview() {
        const raw = scriptTa.value.trim();
        if (!raw) return '';
        const firstLine = raw.split(/\n+/).find(Boolean) || '';
        return firstLine.slice(0, 72);
      },
      getStats() {
        return { ...stats };
      },
      async stopLocalMedia() {
        await stopRecording(true);
        try { audioPlayer.pause(); } catch (e) { /* ignore */ }
      },
      async destroy() {
        await stopRecording(true);
        try { audioPlayer.pause(); } catch (e) { /* ignore */ }
        if (audioObjUrl && audioObjUrl.startsWith('blob:')) {
          try { URL.revokeObjectURL(audioObjUrl); } catch (e) { /* ignore */ }
        }
        audioObjUrl = null;
      },
    };
  }

  return { mount, buildCourseScript };
})();
