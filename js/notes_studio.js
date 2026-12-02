// ===== Notes to Knowledge Study Studio (`js/notes_studio.js`) =====
// Vanilla JS modal accessible via Stonegate STUDY LIBRARY & Bedroom Bookshelf:
//   - Per-student Notebooks (Matieres) separating Course docs & Handwritten/PDF Student Notes
//   - Citation-Verified FR/EN RAG Chat with clickable [file, p. X] passage popovers
//   - Structured Chapter Course (with aligned `Your notes` & `Key point` boxes)
//   - Revision Sheet (`My Notes vs The Course`: ✅ Noted / 🟡 Partial / ❌ Missing / ➕ Added / ⚠️ Check)
//   - Independent LLM Judge (NVIDIA Nemotron Super-VL / Nano-Omni OR Local GPU DeepSeek-R1 vs Llama-3.1)

const NotesStudio = (() => {
  function escHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function readFileAsDataUrl(file) {
    return new Promise((res) => {
      const r = new FileReader();
      r.onload = () => res(r.result);
      r.onerror = () => res(null);
      r.readAsDataURL(file);
    });
  }

  function open(initialTab = 'chat') {
    return new Promise((resolve) => {
      const layer = document.getElementById('menu-layer') || document.body;
      const backdrop = document.createElement('div');
      backdrop.className = 'ai-modal-backdrop';

      const card = document.createElement('div');
      card.className = 'ai-modal-card oral-coach-card n2k-card';
      card.innerHTML = `
        <div class="oral-top-bar">
          <div style="display:flex;align-items:center;gap:6px;min-width:0">
            <span class="ai-dot" id="n2k-net-dot"></span>
            <span class="n2k-brand">NOTES TO KNOWLEDGE</span>
            <select id="n2k-nb-sel" class="ov-input" style="max-width:165px"></select>
            <button type="button" class="ov-file-label" id="n2k-new-nb-btn">+ SUBJ</button>
          </div>
          <div style="display:flex;align-items:center;gap:5px">
            <select id="n2k-lang-sel" class="ov-input">
              <option value="auto" selected>LANG: AUTO</option>
              <option value="fr">FR</option>
              <option value="en">EN</option>
            </select>
            <span class="pc-backend-badge" id="n2k-engine-badge">Checking...</span>
            <button type="button" class="ov-file-label" id="n2k-key-toggle">API KEY</button>
            <button type="button" class="ai-btn-mini" id="n2k-close-btn">CLOSE [ESC]</button>
          </div>
        </div>

        <div class="n2k-inline-bar" id="n2k-new-nb-bar" style="display:none">
          <span style="font-family:var(--px-font);font-size:6.5px;color:#ffe088">NEW SUBJECT:</span>
          <input type="text" id="n2k-new-nb-inp" class="ov-input" style="flex:1" placeholder="e.g. Biologie, Machine Learning, Databases...">
          <button type="button" class="ai-btn-primary" style="padding:3px 9px;font-size:6.5px" id="n2k-new-nb-go">CREATE</button>
          <button type="button" class="ai-btn-mini off" id="n2k-new-nb-cancel">CANCEL</button>
        </div>

        <div class="n2k-inline-bar" id="n2k-key-bar" style="display:none">
          <span style="font-family:var(--px-font);font-size:6.5px;color:#88e4ff">NVIDIA NIM KEY (RAM ONLY):</span>
          <input type="password" id="n2k-key-inp" class="ov-input" style="flex:1" placeholder="Optional NVIDIA API key (uses Local Kaggle GPU if empty)">
          <button type="button" class="ai-btn-primary" style="padding:3px 9px;font-size:6.5px" id="n2k-key-save">SAVE</button>
          <button type="button" class="ai-btn-mini off" id="n2k-key-clear">CLEAR</button>
        </div>

        <div class="n2k-main-grid">
          <!-- Left: Sources Management (Course docs + Handwritten/Typed Student Notes) -->
          <div class="n2k-left-col">
            <div class="n2k-sec-head">
              <span>SOURCES (COURSE &amp; NOTES)</span>
              <button type="button" class="ov-file-label" id="n2k-sync-btn" title="Sync active RPG course">SYNC RPG</button>
            </div>
            <div class="n2k-src-actions">
              <label class="ov-file-label">+ COURSE<input type="file" id="n2k-up-course" accept=".pdf,.docx,.txt,.md" style="display:none"></label>
              <label class="ov-file-label" style="border-color:#d8a438;color:#ffe490">+ NOTES<input type="file" id="n2k-up-notes" accept=".pdf,.png,.jpg,.jpeg,.webp,.txt,.md,.docx" style="display:none"></label>
              <button type="button" class="ov-file-label" id="n2k-paste-toggle">PASTE TEXT</button>
            </div>
            <div class="n2k-paste-box" id="n2k-paste-box" style="display:none">
              <div style="display:flex;gap:4px;align-items:center">
                <select id="n2k-paste-role" class="ov-input">
                  <option value="notes" selected>Role: Student Notes</option>
                  <option value="course">Role: Course Doc</option>
                </select>
                <input type="text" id="n2k-paste-name" class="ov-input" style="flex:1;min-width:60px" value="my_notes.md">
              </div>
              <textarea id="n2k-paste-ta" class="psa-textarea" style="min-height:54px" placeholder="Paste lecture notes or course excerpt..."></textarea>
              <div style="display:flex;gap:4px;justify-content:flex-end">
                <button type="button" class="ai-btn-primary" style="padding:3px 8px;font-size:6.5px" id="n2k-paste-add">ADD SOURCE</button>
              </div>
            </div>
            <div class="n2k-prog-line" id="n2k-src-prog" style="display:none"></div>
            <div class="n2k-sources-scroll" id="n2k-sources-list"></div>
          </div>

          <!-- Right: 4-Tab Study Workspace -->
          <div class="n2k-right-col">
            <div class="psa-tabs-row">
              <button type="button" class="psa-tab-btn" id="n2k-tab-chat">[1] RAG CHAT</button>
              <button type="button" class="psa-tab-btn" id="n2k-tab-course">[2] COURSE</button>
              <button type="button" class="psa-tab-btn" id="n2k-tab-revision">[3] REVISION SHEET</button>
              <button type="button" class="psa-tab-btn" id="n2k-tab-judge">[4] JUDGE &amp; ENGINE</button>
            </div>

            <!-- TAB 1: RAG CHAT -->
            <div class="n2k-tab-pane" id="n2k-pane-chat">
              <div class="n2k-chips-row">
                <button type="button" class="n2k-chip" data-q="What are the core mechanisms explained in the course?">Core mechanisms</button>
                <button type="button" class="n2k-chip" data-q="Quels sont les points à retenir dans mes sources ?">Points à retenir (FR)</button>
                <button type="button" class="n2k-chip" data-q="What topic is NOT covered by my notes yet?">Missing in notes</button>
              </div>
              <div class="n2k-scroll-box" id="n2k-chat-scroll"></div>
              <div class="n2k-chat-bar">
                <input type="text" id="n2k-chat-inp" class="ov-input" style="flex:1" placeholder="Ask in EN or FR (answers cite [file, p. X])...">
                <button type="button" class="ai-btn-primary" style="padding:5px 10px;font-size:7px" id="n2k-chat-send">ASK</button>
                <button type="button" class="ov-file-label" id="n2k-judge-last-btn" title="Judge last RAG answer">JUDGE LAST</button>
              </div>
            </div>

            <!-- TAB 2: STRUCTURED COURSE -->
            <div class="n2k-tab-pane" id="n2k-pane-course" style="display:none">
              <div class="n2k-gen-bar">
                <button type="button" class="ai-btn-primary" style="padding:4px 9px;font-size:7px" id="n2k-gen-course-btn">GENERATE STRUCTURED COURSE</button>
                <span class="psa-status-txt" id="n2k-course-status">Builds chapters &amp; attaches matching student notes.</span>
              </div>
              <div class="n2k-scroll-box" id="n2k-course-body"></div>
            </div>

            <!-- TAB 3: REVISION SHEET -->
            <div class="n2k-tab-pane" id="n2k-pane-revision" style="display:none">
              <div class="n2k-gen-bar">
                <button type="button" class="ai-btn-primary" style="padding:4px 9px;font-size:7px" id="n2k-gen-rev-btn">BUILD REVISION SHEET</button>
                <button type="button" class="ov-file-label" id="n2k-judge-rev-btn">JUDGE SHEET</button>
                <span class="psa-status-txt" id="n2k-rev-status">Compares My Notes vs The Course (Noted / Partial / Missing).</span>
              </div>
              <div class="n2k-scroll-box" id="n2k-rev-body"></div>
            </div>

            <!-- TAB 4: JUDGE & ENGINE -->
            <div class="n2k-tab-pane" id="n2k-pane-judge" style="display:none">
              <div class="n2k-scroll-box" id="n2k-judge-body"></div>
            </div>
          </div>
        </div>
      `;
      backdrop.appendChild(card);
      layer.appendChild(backdrop);

      const netDot = card.querySelector('#n2k-net-dot');
      const nbSel = card.querySelector('#n2k-nb-sel');
      const newNbBtn = card.querySelector('#n2k-new-nb-btn');
      const newNbBar = card.querySelector('#n2k-new-nb-bar');
      const newNbInp = card.querySelector('#n2k-new-nb-inp');
      const newNbGo = card.querySelector('#n2k-new-nb-go');
      const newNbCancel = card.querySelector('#n2k-new-nb-cancel');
      const langSel = card.querySelector('#n2k-lang-sel');
      const engineBadge = card.querySelector('#n2k-engine-badge');
      const keyToggle = card.querySelector('#n2k-key-toggle');
      const keyBar = card.querySelector('#n2k-key-bar');
      const keyInp = card.querySelector('#n2k-key-inp');
      const keySave = card.querySelector('#n2k-key-save');
      const keyClear = card.querySelector('#n2k-key-clear');
      const closeBtn = card.querySelector('#n2k-close-btn');

      const syncBtn = card.querySelector('#n2k-sync-btn');
      const upCourseInp = card.querySelector('#n2k-up-course');
      const upNotesInp = card.querySelector('#n2k-up-notes');
      const pasteToggle = card.querySelector('#n2k-paste-toggle');
      const pasteBox = card.querySelector('#n2k-paste-box');
      const pasteRole = card.querySelector('#n2k-paste-role');
      const pasteName = card.querySelector('#n2k-paste-name');
      const pasteTa = card.querySelector('#n2k-paste-ta');
      const pasteAdd = card.querySelector('#n2k-paste-add');
      const srcProg = card.querySelector('#n2k-src-prog');
      const sourcesList = card.querySelector('#n2k-sources-list');

      const tabs = {
        chat: card.querySelector('#n2k-tab-chat'),
        course: card.querySelector('#n2k-tab-course'),
        revision: card.querySelector('#n2k-tab-revision'),
        judge: card.querySelector('#n2k-tab-judge'),
      };
      const panes = {
        chat: card.querySelector('#n2k-pane-chat'),
        course: card.querySelector('#n2k-pane-course'),
        revision: card.querySelector('#n2k-pane-revision'),
        judge: card.querySelector('#n2k-pane-judge'),
      };
      const chatScroll = card.querySelector('#n2k-chat-scroll');
      const chatInp = card.querySelector('#n2k-chat-inp');
      const chatSend = card.querySelector('#n2k-chat-send');
      const judgeLastBtn = card.querySelector('#n2k-judge-last-btn');
      const genCourseBtn = card.querySelector('#n2k-gen-course-btn');
      const courseStatusEl = card.querySelector('#n2k-course-status');
      const courseBody = card.querySelector('#n2k-course-body');
      const genRevBtn = card.querySelector('#n2k-gen-rev-btn');
      const judgeRevBtn = card.querySelector('#n2k-judge-rev-btn');
      const revStatusEl = card.querySelector('#n2k-rev-status');
      const revBody = card.querySelector('#n2k-rev-body');
      const judgeBody = card.querySelector('#n2k-judge-body');

      let closed = false;
      let busy = false;
      let activeTab = panes[initialTab] ? initialTab : 'chat';
      let statusInfo = null;
      let notebooks = [];
      let activeNbId = null;
      let detail = null;
      const stats = { chats: 0, generated: 0, judged: 0 };

      function playSfx(name) {
        if (typeof Sfx !== 'undefined' && Sfx[name]) Sfx[name]();
      }

      function switchTab(which) {
        activeTab = which;
        Object.keys(tabs).forEach(k => {
          tabs[k].classList.toggle('active', k === which);
          panes[k].style.display = k === which ? 'flex' : 'none';
        });
        if (which === 'judge') renderJudgePane();
      }

      function renderStatus() {
        if (!statusInfo) return;
        netDot.classList.toggle('offline', !statusInfo.online);
        engineBadge.textContent = statusInfo.writer_label || (statusInfo.online ? 'Ready' : 'Offline JS');
        if (statusInfo.has_nvidia_key) {
          keyToggle.textContent = `KEY ✓ (${statusInfo.nvidia_key_hint || 'set'})`;
        } else {
          keyToggle.textContent = 'API KEY';
        }
      }

      function renderAll() {
        nbSel.innerHTML = notebooks.map(n => `<option value="${escHtml(n.id)}" ${n.id === activeNbId ? 'selected' : ''}>${escHtml(n.title)}</option>`).join('');
        renderSources();
        renderChat();
        renderCourse();
        renderRevision();
        if (activeTab === 'judge') renderJudgePane();
      }

      function renderSources() {
        const list = (detail && detail.sources) || [];
        if (!list.length) {
          sourcesList.innerHTML = '<div class="psa-muted-note">No sources yet. Upload a course PDF or paste notes!</div>';
          return;
        }
        sourcesList.innerHTML = '';
        list.forEach(s => {
          const row = document.createElement('div');
          row.className = 'n2k-src-row';
          const isNote = s.role === 'notes';
          row.innerHTML = `
            <div style="display:flex;align-items:center;gap:5px;min-width:0;flex:1">
              <input type="checkbox" ${s.selected ? 'checked' : ''} title="Include in search & generation">
              <span class="n2k-role-pill ${isNote ? 'notes' : 'course'}">${isNote ? 'NOTES' : 'COURSE'}</span>
              <span class="n2k-src-name" title="${escHtml(s.filename)}">${escHtml(s.filename)}</span>
            </div>
            <div style="display:flex;align-items:center;gap:4px">
              <span class="n2k-meta">${s.page_count || 1}p·${s.word_count || 0}w</span>
              <button type="button" class="n2k-del-btn" title="Remove source">&times;</button>
            </div>
          `;
          row.querySelector('input').onchange = async (e) => {
            const r = await AITutor.notesToggleSource({ source_id: s.id, selected: e.target.checked });
            if (r && r.detail) { detail = r.detail; renderAll(); }
            playSfx('cursor');
          };
          row.querySelector('.n2k-del-btn').onclick = async () => {
            const r = await AITutor.notesToggleSource({ source_id: s.id, delete: true });
            if (r && r.detail) { detail = r.detail; renderAll(); }
            playSfx('cancel');
          };
          sourcesList.appendChild(row);
        });
      }

      function renderChat() {
        const hist = (detail && detail.chat_history) || [];
        if (!hist.length) {
          chatScroll.innerHTML = '<div class="psa-section-box">Ask any question about your uploaded course &amp; handwritten notes! Answers include verified clickable citations <b>[file, p. X]</b> and honestly refuse topics absent from your notes.</div>';
          return;
        }
        chatScroll.innerHTML = '';
        hist.forEach((turn, idx) => {
          const uDiv = document.createElement('div');
          uDiv.className = 'pc-rag-bubble user';
          uDiv.innerHTML = `<b>YOU:</b> ${escHtml(turn.question)}`;
          chatScroll.appendChild(uDiv);

          const aDiv = document.createElement('div');
          aDiv.className = 'pc-rag-bubble host';
          const cites = Array.isArray(turn.citations) ? turn.citations : [];
          const citeBtns = cites.map(c =>
            `<button type="button" class="n2k-cite-btn" data-cidx="${c.n}">[${c.n}] ${escHtml(c.filename)}${c.page ? ' p.' + c.page : ''}</button>`
          ).join(' ');
          let jHtml = '';
          if (turn.judge && turn.judge.marks) {
            const m = turn.judge.marks;
            jHtml = `<div class="n2k-judge-strip">⚖ JUDGE (${escHtml(turn.judge.judge_model)}): Faith=${m.faithfulness.score} · Cite=${m.citations.score} · Rel=${m.relevance.score}</div>`;
          }
          aDiv.innerHTML = `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:5px;margin-bottom:2px">
              <span style="font-family:var(--px-font);font-size:6px;color:#d6b8ff">${turn.not_found ? 'HONEST REFUSAL' : 'LIBRARIAN AI'} (${escHtml(turn.writer_model || 'local')})</span>
              ${!turn.not_found ? `<button type="button" class="ov-file-label n2k-msg-judge" style="font-size:5.5px;padding:2px 5px">⚖ JUDGE</button>` : ''}
            </div>
            <div>${escHtml(turn.answer)}</div>
            ${citeBtns ? `<div class="n2k-cite-row">${citeBtns}</div><div class="n2k-snippet-pop" style="display:none"></div>` : ''}
            ${jHtml}
          `;
          const pop = aDiv.querySelector('.n2k-snippet-pop');
          aDiv.querySelectorAll('.n2k-cite-btn').forEach(btn => {
            btn.onclick = () => {
              const c = cites.find(x => String(x.n) === String(btn.dataset.cidx));
              if (!c || !pop) return;
              const showing = pop.style.display === 'block' && pop.dataset.active === String(c.n);
              if (showing) { pop.style.display = 'none'; pop.dataset.active = ''; return; }
              pop.dataset.active = String(c.n);
              pop.style.display = 'block';
              pop.innerHTML = `<b>[${c.n}] ${escHtml(c.filename)}${c.page ? ', p. ' + c.page : ''} (${escHtml(c.role)}):</b> &ldquo;${escHtml(c.snippet)}&rdquo;`;
              playSfx('cursor');
            };
          });
          const jBtn = aDiv.querySelector('.n2k-msg-judge');
          if (jBtn) {
            jBtn.onclick = async () => {
              jBtn.disabled = true;
              const jr = await AITutor.notesJudge({ notebook_id: activeNbId, target: 'chat', msg_id: turn.id });
              if (jr && !jr.error) { turn.judge = jr; stats.judged += 1; playSfx('statUp'); }
              else playSfx('statDown');
              renderChat();
            };
          }
          chatScroll.appendChild(aDiv);
        });
        chatScroll.scrollTop = chatScroll.scrollHeight;
      }

      function renderCourse() {
        const art = detail && detail.course;
        if (!art || !art.payload) {
          courseBody.innerHTML = '<div class="psa-section-box">Click <b>GENERATE STRUCTURED COURSE</b> to organize selected sources by chapter, attach matching student notes (<i>Your notes</i>), and preserve <b>À retenir</b> boxes.</div>';
          return;
        }
        const p = art.payload;
        const chs = Array.isArray(p.chapters) ? p.chapters : [];
        courseStatusEl.textContent = `${chs.length} chapter(s) · Writer: ${p.writer_model || 'local'}`;
        courseBody.innerHTML = chs.map(ch => `
          <div class="psa-match-row">
            <div class="psa-match-top">
              <span class="psa-sec-heading" style="flex:1">${escHtml(ch.title)}</span>
              ${(ch.pages && ch.pages.length) ? `<span class="n2k-meta">p. ${ch.pages.join(', ')}</span>` : ''}
            </div>
            ${ch.body ? `<div style="white-space:pre-line;color:#edf4fc">${escHtml(ch.body)}</div>` : ''}
            ${(ch.important || []).map(im => `<div class="psa-section-box" style="border-color:#58b8f8"><b>&#128204; À retenir:</b> ${escHtml(im.text)} <span class="psa-id-tags">${escHtml(im.citation || '')}</span></div>`).join('')}
            ${(ch.notes && ch.notes.length) ? `<div class="psa-section-box" style="border-color:#f0c048"><b style="color:#ffe484">&#9997;&#65039; Your Notes:</b>${ch.notes.map(n => `<div>&bull; ${escHtml(n)}</div>`).join('')}</div>` : ''}
          </div>
        `).join('') || '<div class="psa-muted-note">No chapters generated.</div>';
      }

      function renderRevision() {
        const art = detail && detail.revision;
        if (!art || !art.payload) {
          revBody.innerHTML = '<div class="psa-section-box">Click <b>BUILD REVISION SHEET</b> to extract <b>&#127919; Exam Essentials</b> per chapter and automatically score your notes coverage (<b>&#9989; Noted</b> / <b>&#128993; Partial</b> / <b>&#10060; Missing</b> + <b>&#10133; Added</b> + <b>&#9888;&#65039; To Check</b>).</div>';
          return;
        }
        const p = art.payload;
        const j = art.judge;
        const chs = Array.isArray(p.chapters) ? p.chapters : [];
        revStatusEl.textContent = `${chs.length} chapter(s) · Writer: ${p.writer_model || 'local'}`;

        let html = '';
        if (j && !j.error) {
          html += `<div class="psa-challenge-box"><b>⚖ INDEPENDENT JUDGE (${escHtml(j.judge_model)} vs ${escHtml(j.writer_model)}):</b> ${j.supported}/${j.total_points} points supported (${Math.round((j.support_rate || 0) * 100)}%)</div>`;
        }
        html += chs.map(ch => {
          const noted = new Set(ch.noted || []);
          const part = new Set(ch.partly_noted || []);
          const essRows = (ch.essentiel || []).map(pt => {
            const pill = !ch.has_notes
              ? '<span class="psa-pill nd">NO NOTES</span>'
              : (noted.has(pt) ? '<span class="psa-pill eq">&#9989; NOTED</span>'
                : (part.has(pt) ? '<span class="psa-pill pt">&#128993; PARTIAL</span>' : '<span class="psa-pill ct">&#10060; MISSING</span>'));
            return `<div class="n2k-rev-pt">${pill} <span>${escHtml(pt)}</span></div>`;
          }).join('');
          const addedHtml = (ch.added || []).length
            ? `<div class="n2k-sublist"><b>&#10133; Added by your notes:</b>${ch.added.map(a => `<div>&bull; ${escHtml(a)}</div>`).join('')}</div>` : '';
          const chkHtml = (ch.to_check || []).length
            ? `<div class="n2k-sublist" style="border-left-color:#f0c048"><b>&#9888;&#65039; Words to check:</b>${ch.to_check.map(c => `<div>&ldquo;${escHtml(c.read)}&rdquo; &rarr; <b>${escHtml(c.proposed || 'uncertain reading')}</b> <span class="psa-pill ${c.confirmed ? 'eq' : 'un'}">${c.confirmed ? 'CONFIRMED' : 'UNCERTAIN'}</span> ${escHtml(c.why || '')}</div>`).join('')}</div>` : '';
          return `<div class="psa-match-row">
            <div class="psa-sec-heading">&#127919; ${escHtml(ch.title)}</div>
            ${essRows}
            ${addedHtml}
            ${chkHtml}
          </div>`;
        }).join('');
        revBody.innerHTML = html || '<div class="psa-muted-note">No chapters in revision sheet.</div>';
      }

      function renderJudgePane() {
        const hist = (detail && detail.chat_history) || [];
        const judgedChats = hist.filter(m => m.judge && m.judge.marks);
        const revJudge = detail && detail.revision && detail.revision.judge;
        const writerTxt = (statusInfo && statusInfo.writer_label) || 'Local Writer';
        const judgeTxt = (statusInfo && statusInfo.judge_label) || 'Independent Judge';

        judgeBody.innerHTML = `
          <div class="psa-section-box">
            <div><b>Active Writer Model:</b> ${escHtml(writerTxt)}</div>
            <div><b>Independent Judge Model:</b> ${escHtml(judgeTxt)} <span class="n2k-meta">(Strictly distinct from writer)</span></div>
            <div class="psa-muted-note">Hybrid Retrieval: Accent-folded FR/EN BM25 + MiniLM Dense Vectors + RRF Fusion${statusInfo && statusInfo.has_nvidia_key ? ' + NVIDIA NIM Nemotron' : ' + Local Kaggle GPU'}</div>
          </div>
          <div class="psa-subhead">RECENT CHAT JUDGMENTS (${judgedChats.length})</div>
          ${judgedChats.length ? judgedChats.slice(-4).map(m => {
            const mk = m.judge.marks;
            return `<div class="psa-impr-card">
              <div><b>Q:</b> ${escHtml(m.question)}</div>
              <div class="n2k-meta">Writer: ${escHtml(m.judge.writer_model)} &rarr; Judge: ${escHtml(m.judge.judge_model)}</div>
              <div>Faithfulness: <b>${mk.faithfulness.score}</b> (${escHtml(mk.faithfulness.reason)})</div>
              <div>Citations: <b>${mk.citations.score}</b> (${escHtml(mk.citations.reason)})</div>
              <div>Relevance: <b>${mk.relevance.score}</b> (${escHtml(mk.relevance.reason)})</div>
            </div>`;
          }).join('') : '<div class="psa-muted-note">Ask a question in [1] RAG CHAT and press JUDGE LAST to evaluate Faithfulness, Citations &amp; Relevance.</div>'}
          <div class="psa-subhead">REVISION SHEET VERIFICATION</div>
          ${revJudge ? `<div class="psa-challenge-box">
            <div><b>${revJudge.supported}/${revJudge.total_points}</b> key points verified supported (${Math.round((revJudge.support_rate || 0) * 100)}%) · Judge: ${escHtml(revJudge.judge_model)}</div>
            ${(revJudge.verdicts || []).slice(0, 6).map(v => `<div class="n2k-meta">#${v.index} [${escHtml(v.verdict)}]: ${escHtml(v.reason || '')}</div>`).join('')}
          </div>` : '<div class="psa-muted-note">Build a revision sheet in [3] and press JUDGE SHEET to audit support rates.</div>'}
        `;
      }

      async function reloadNotebook(nbId = null) {
        const [st, nbs0] = await Promise.all([AITutor.notesStatus(), AITutor.notesListNotebooks(nbId || activeNbId)]);
        let nbs = nbs0;
        if (st && st.online && nbs && nbs.offline) {
          nbs = await AITutor.notesListNotebooks(nbId || activeNbId);
        }
        statusInfo = st;
        renderStatus();
        if (nbs) {
          notebooks = nbs.notebooks || [];
          activeNbId = nbs.active_notebook_id || (notebooks[0] && notebooks[0].id) || null;
          detail = nbs.detail || null;
          renderAll();
        }
      }

      async function handleUpload(file, role) {
        if (!file || busy) return;
        busy = true;
        srcProg.style.display = 'block';
        srcProg.textContent = `Uploading ${file.name}...`;
        playSfx('select');
        const b64 = /\.(txt|md)$/i.test(file.name) ? null : await readFileAsDataUrl(file);
        const pasted = /\.(txt|md)$/i.test(file.name) ? await file.text() : '';
        const res = await AITutor.notesUploadSource({
          notebook_id: activeNbId,
          role,
          filename: file.name,
          file_b64: b64,
          pasted_text: pasted,
        }, (_pct, msg) => { srcProg.textContent = msg; });
        busy = false;
        if (res && res.detail) {
          detail = res.detail;
          srcProg.textContent = `Indexed ${file.name}!`;
          playSfx('heal');
          renderAll();
        } else {
          srcProg.textContent = (res && res.error) || 'Upload failed.';
          playSfx('statDown');
        }
      }

      async function sendChat() {
        const q = chatInp.value.trim();
        if (!q || busy) return;
        busy = true;
        chatInp.value = '';
        chatSend.disabled = true;
        playSfx('select');
        const hist = ((detail && detail.chat_history) || []).slice(-3);
        const turn = await AITutor.notesChat({
          notebook_id: activeNbId,
          question: q,
          language: langSel.value,
          history: hist,
        });
        busy = false;
        chatSend.disabled = false;
        if (turn && !turn.error) {
          if (!detail) detail = { sources: [], chat_history: [] };
          detail.chat_history.push(turn);
          stats.chats += 1;
          playSfx(turn.not_found ? 'statDown' : 'statUp');
          renderChat();
        }
      }

      // Wire events
      Object.keys(tabs).forEach(k => {
        tabs[k].onclick = () => { playSfx('cursor'); switchTab(k); };
      });
      nbSel.onchange = () => { playSfx('cursor'); reloadNotebook(nbSel.value); };
      newNbBtn.onclick = () => { newNbBar.style.display = newNbBar.style.display === 'none' ? 'flex' : 'none'; if (newNbBar.style.display !== 'none') newNbInp.focus(); };
      newNbCancel.onclick = () => { newNbBar.style.display = 'none'; };
      newNbGo.onclick = async () => {
        const t = newNbInp.value.trim();
        if (!t) return;
        const r = await AITutor.notesCreateNotebook(t);
        if (r && r.notebooks) {
          notebooks = r.notebooks; activeNbId = r.active_notebook_id; detail = r.detail;
          newNbInp.value = ''; newNbBar.style.display = 'none';
          playSfx('select'); renderAll();
        }
      };
      keyToggle.onclick = () => { keyBar.style.display = keyBar.style.display === 'none' ? 'flex' : 'none'; if (keyBar.style.display !== 'none') keyInp.focus(); };
      keySave.onclick = async () => {
        statusInfo = await AITutor.notesSetApiKey(keyInp.value.trim());
        keyInp.value = '';
        keyBar.style.display = 'none';
        playSfx('select');
        renderStatus();
      };
      keyClear.onclick = async () => {
        statusInfo = await AITutor.notesSetApiKey('');
        keyBar.style.display = 'none';
        playSfx('cancel');
        renderStatus();
      };

      syncBtn.onclick = async () => {
        srcProg.style.display = 'block';
        srcProg.textContent = 'Syncing active RPG course...';
        const r = await AITutor.notesSyncCourse(activeNbId);
        if (r && r.detail) { notebooks = r.notebooks || notebooks; activeNbId = r.active_notebook_id || activeNbId; detail = r.detail; renderAll(); }
        srcProg.textContent = 'Active RPG course synced!';
        playSfx('select');
      };
      upCourseInp.onchange = () => {
        const f = upCourseInp.files && upCourseInp.files[0];
        upCourseInp.value = '';
        if (f) handleUpload(f, 'course');
      };
      upNotesInp.onchange = () => {
        const f = upNotesInp.files && upNotesInp.files[0];
        upNotesInp.value = '';
        if (f) handleUpload(f, 'notes');
      };
      pasteToggle.onclick = () => { pasteBox.style.display = pasteBox.style.display === 'none' ? 'flex' : 'none'; };
      pasteAdd.onclick = async () => {
        const txt = pasteTa.value.trim();
        if (!txt || busy) return;
        busy = true;
        srcProg.style.display = 'block';
        srcProg.textContent = 'Indexing pasted text...';
        const res = await AITutor.notesUploadSource({
          notebook_id: activeNbId,
          role: pasteRole.value,
          filename: pasteName.value.trim() || 'pasted_notes.md',
          pasted_text: txt,
        }, (_pct, msg) => { srcProg.textContent = msg; });
        busy = false;
        if (res && res.detail) {
          detail = res.detail; pasteTa.value = ''; pasteBox.style.display = 'none';
          srcProg.textContent = 'Added pasted source!'; playSfx('heal'); renderAll();
        } else {
          srcProg.textContent = (res && res.error) || 'Failed to add pasted text.';
          playSfx('statDown');
        }
      };

      card.querySelectorAll('.n2k-chip').forEach(ch => {
        ch.onclick = () => { chatInp.value = ch.dataset.q; sendChat(); };
      });
      chatSend.onclick = sendChat;
      chatInp.onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); sendChat(); } };
      judgeLastBtn.onclick = async () => {
        const jr = await AITutor.notesJudge({ notebook_id: activeNbId, target: 'chat' });
        if (jr && !jr.error) {
          const hist = (detail && detail.chat_history) || [];
          const hit = hist.find(m => m.id === jr.msg_id) || hist[hist.length - 1];
          if (hit) hit.judge = jr;
          stats.judged += 1;
          playSfx('statUp');
          renderChat();
        } else {
          playSfx('statDown');
        }
      };

      genCourseBtn.onclick = async () => {
        if (busy) return;
        busy = true;
        genCourseBtn.disabled = true;
        playSfx('select');
        const out = await AITutor.notesGenerate({ notebook_id: activeNbId, kind: 'course', language: langSel.value },
          (_pct, msg) => { courseStatusEl.textContent = msg; });
        busy = false;
        genCourseBtn.disabled = false;
        if (out && out.detail) { detail = out.detail; stats.generated += 1; playSfx('heal'); renderAll(); }
        else { courseStatusEl.textContent = (out && out.error) || 'Failed.'; playSfx('statDown'); }
      };

      genRevBtn.onclick = async () => {
        if (busy) return;
        busy = true;
        genRevBtn.disabled = true;
        playSfx('select');
        const out = await AITutor.notesGenerate({ notebook_id: activeNbId, kind: 'revision', language: langSel.value },
          (_pct, msg) => { revStatusEl.textContent = msg; });
        busy = false;
        genRevBtn.disabled = false;
        if (out && out.detail) { detail = out.detail; stats.generated += 1; playSfx('heal'); renderAll(); }
        else { revStatusEl.textContent = (out && out.error) || 'Failed.'; playSfx('statDown'); }
      };

      judgeRevBtn.onclick = async () => {
        judgeRevBtn.disabled = true;
        const jr = await AITutor.notesJudge({ notebook_id: activeNbId, target: 'revision' });
        judgeRevBtn.disabled = false;
        if (jr && !jr.error && detail && detail.revision) {
          detail.revision.judge = jr;
          stats.judged += 1;
          playSfx('statUp');
          renderRevision();
        } else {
          revStatusEl.textContent = (jr && jr.error) || 'Generate a revision sheet first.';
          playSfx('statDown');
        }
      };

      function closeModal() {
        if (closed) return;
        closed = true;
        window.removeEventListener('keydown', onKey, true);
        if (unsubTouch) { unsubTouch(); unsubTouch = null; }
        backdrop.remove();
        if (typeof Input !== 'undefined' && Input.clearPressed) Input.clearPressed();
        resolve({ ...stats });
      }

      function onKey(e) {
        const tag = e.target && e.target.tagName;
        const inInp = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
        if (e.key === 'Escape' || (!inInp && (e.key === 'x' || e.key === 'X' || e.key === 'q' || e.key === 'Q'))) {
          e.preventDefault();
          e.stopPropagation();
          playSfx('cancel');
          closeModal();
          return;
        }
        if (inInp) e.stopPropagation();
      }

      closeBtn.onclick = () => { playSfx('cancel'); closeModal(); };
      window.addEventListener('keydown', onKey, true);
      let unsubTouch = (typeof Input !== 'undefined' && Input.listen)
        ? Input.listen(['b', 'start'], () => { playSfx('cancel'); closeModal(); })
        : null;

      switchTab(activeTab);
      reloadNotebook();
    });
  }

  return { open };
})();
