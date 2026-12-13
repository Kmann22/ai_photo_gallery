/* Voice questions. Any button with data-voice="#inputId" becomes a mic for that input.
   data-voice-submit sends the form as soon as the words are in.
   Engine comes from <body data-voice-engine="whisper|browser|off"> (set by the server):
     whisper -> record a short clip, POST it to /api/transcribe (local Whisper)
     browser -> the browser's own speech recognition (live words as you speak) */
(() => {
  const engine = document.body.dataset.voiceEngine || 'browser';
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const canRecord = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
  const MAX_MS = 15000;

  document.querySelectorAll('button[data-voice]').forEach(btn => {
    const input = document.querySelector(btn.dataset.voice);
    const mode = engine === 'off' ? null : (engine === 'whisper' && canRecord) ? 'whisper' : (SR ? 'browser' : (canRecord && engine === 'whisper' ? 'whisper' : null));
    if (!input || !mode) { btn.hidden = true; return; }
    btn.hidden = false;
    const placeholder = input.placeholder;
    let rec = null, recorder = null, timer = null;

    const state = s => {
      btn.dataset.state = s;
      btn.setAttribute('aria-pressed', s === 'listening' ? 'true' : 'false');
      const label = { idle: 'Ask with your voice', listening: 'Listening… click to stop', working: 'Turning speech into text…' }[s];
      btn.setAttribute('aria-label', label); btn.title = label;
      input.placeholder = s === 'listening' ? 'Listening…' : s === 'working' ? 'Transcribing…' : placeholder;
    };
    const finish = text => {
      state('idle');
      text = (text || '').trim();
      if (!text) return;
      input.value = text;
      input.dispatchEvent(new Event('input', { bubbles: true }));
      if ('voiceSubmit' in btn.dataset && input.form) input.form.requestSubmit ? input.form.requestSubmit() : input.form.submit();
    };
    const fail = msg => { state('idle'); input.value = ''; input.placeholder = msg; setTimeout(() => { if (btn.dataset.state === 'idle') input.placeholder = placeholder; }, 3500); };

    function useBrowser() {
      if (rec) { rec.stop(); return; }
      rec = new SR();
      rec.lang = navigator.language || 'en-US';
      rec.interimResults = true;
      let final = '';
      rec.onresult = e => {
        let interim = '';
        for (let i = e.resultIndex; i < e.results.length; i++) {
          const t = e.results[i][0].transcript;
          if (e.results[i].isFinal) final += t; else interim += t;
        }
        input.value = (final + interim).trim();               // words appear as you speak
      };
      rec.onerror = e => fail(e.error === 'not-allowed' ? 'Microphone access is blocked for this site' : "I didn't catch that. Try again?");
      rec.onend = () => { rec = null; final.trim() ? finish(final) : (btn.dataset.state === 'listening' && state('idle')); };
      state('listening');
      rec.start();
    }

    async function useWhisper() {
      if (recorder && recorder.state === 'recording') { recorder.stop(); return; }
      let stream;
      try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
      catch { return fail('Microphone access is blocked for this site'); }
      const type = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4'].find(t => MediaRecorder.isTypeSupported(t)) || '';
      const chunks = [];
      recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
      recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      recorder.onstop = async () => {
        clearTimeout(timer);
        stream.getTracks().forEach(t => t.stop());
        state('working');
        const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
        const ext = blob.type.includes('ogg') ? 'ogg' : blob.type.includes('mp4') ? 'mp4' : 'webm';
        const body = new FormData();
        body.append('audio', blob, 'question.' + ext);
        try {
          const r = await fetch('/api/transcribe', { method: 'POST', body });
          const d = await r.json();
          r.ok ? finish(d.text) : fail(d.error || 'Transcription failed');
        } catch { fail('Could not reach the server'); }
      };
      recorder.start();
      state('listening');
      timer = setTimeout(() => recorder.state === 'recording' && recorder.stop(), MAX_MS);
    }

    btn.addEventListener('click', () => (mode === 'browser' ? useBrowser() : useWhisper()));
    state('idle');
  });
})();
