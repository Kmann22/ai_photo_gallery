/* Visual Diary: shared front-end pieces.
   Theme switch, 3D carousel, "view all" sheet, search overlay, toasts. */
(() => {
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const typing = () => /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName);

  // ---------- theme (the class is set in <head> before paint; this flips and remembers it) ----------
  function setTheme(t) {
    document.documentElement.classList.remove('vd-dark', 'vd-light');
    document.documentElement.classList.add('vd-' + t);
    try { localStorage.setItem('vd-theme', t); } catch (e) {}
    document.querySelectorAll('[data-theme-toggle]').forEach(b => b.setAttribute('aria-label', t === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'));
  }
  document.querySelectorAll('[data-theme-toggle]').forEach(b => b.addEventListener('click', () => {
    setTheme(document.documentElement.classList.contains('vd-dark') ? 'light' : 'dark');
    b.querySelectorAll('svg').forEach(s => { s.style.animation = 'none'; void s.offsetWidth; s.style.animation = ''; });
  }));
  setTheme(document.documentElement.classList.contains('vd-light') ? 'light' : 'dark');

  // ---------- toast ----------
  function toast(msg) {
    document.querySelectorAll('.toast').forEach(t => t.remove());
    const t = document.createElement('div');
    t.className = 'toast'; t.setAttribute('role', 'status'); t.textContent = msg;
    document.body.appendChild(t);
    setTimeout(() => t.remove(), 2700);
  }

  // ---------- overlays: search + sheet ----------
  const searchOv = document.getElementById('search-ov');
  function openSearch() {
    if (!searchOv) return;
    searchOv.hidden = false;
    setTimeout(() => searchOv.querySelector('input[type=text]')?.focus(), 30);
  }
  document.querySelectorAll('[data-open-search]').forEach(b => b.addEventListener('click', e => { e.preventDefault(); openSearch(); }));
  searchOv?.addEventListener('click', e => { if (e.target === searchOv) searchOv.hidden = true; });
  searchOv?.querySelector('[data-close]')?.addEventListener('click', () => { searchOv.hidden = true; });
  const sForm = document.getElementById('search-form'), sImg = document.getElementById('search-image');
  sImg?.addEventListener('change', () => { if (sImg.files.length) { sForm.action = '/search_image'; sForm.submit(); } });
  sForm?.addEventListener('submit', () => { if (!sImg.files.length) sForm.action = '/search'; });

  let sheet;
  function openSheet(title, photos) {
    sheet?.remove();
    sheet = document.createElement('div');
    sheet.className = 'sheet'; sheet.setAttribute('role', 'dialog'); sheet.setAttribute('aria-label', title);
    sheet.innerHTML = `<div class="sheet-head"><h2 class="display d-md">${esc(title)} <span class="muted">· ${photos.length}</span></h2>
      <button class="icon-btn" data-close aria-label="Close"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div>
      <div class="sheet-grid">${photos.map((p, i) => `<a class="tile" href="${esc(p.href)}" style="animation-delay:${Math.min(i, 24) * 0.04}s"><img src="${esc(p.url)}" alt="" loading="lazy"><span class="cap show"><b>${esc(p.title)}</b><span>${esc(p.caption || p.line || '')}</span></span></a>`).join('')}</div>`;
    document.body.appendChild(sheet);
    sheet.querySelector('[data-close]').onclick = () => sheet.remove();
    sheet.querySelector('[data-close]').focus();
  }
  addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    if (sheet?.isConnected) sheet.remove();
    else if (searchOv && !searchOv.hidden) searchOv.hidden = true;
    document.querySelectorAll('.menu-list').forEach(m => m.hidden = true);
  });

  // ---------- 3D carousel ----------
  class Carousel3D {
    /* opts: titles (big overlaid titles), ambient (element for blurred backdrop), autoplay ms,
       dots, captions (name on each card), onChange(i) */
    constructor(root, photos, opts = {}) {
      this.root = root; this.opts = opts; this.i = 0; this.timer = null;
      root.classList.add('c3d');
      root.innerHTML = `<div class="c3d-stage"></div>
        <button class="icon-btn lg glass c3d-arrow prev" aria-label="Previous photo"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="m15 18-6-6 6-6"/></svg></button>
        <button class="icon-btn lg glass c3d-arrow next" aria-label="Next photo"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg></button>
        <div class="c3d-foot"><span class="c3d-count"></span>${opts.dots === false ? '' : '<div class="c3d-dots"></div>'}${opts.footer || ''}</div>`;
      this.stage = root.querySelector('.c3d-stage');
      root.querySelector('.prev').onclick = () => this.go(this.i - 1, true);
      root.querySelector('.next').onclick = () => this.go(this.i + 1, true);
      let x0 = null;
      this.stage.addEventListener('pointerdown', e => { x0 = e.clientX; });
      this.stage.addEventListener('pointerup', e => { if (x0 !== null && Math.abs(e.clientX - x0) > 40) { this.swiped = true; this.go(this.i + (e.clientX < x0 ? 1 : -1), true); } x0 = null; });
      addEventListener('keydown', e => {
        if (typing() || document.querySelector('.sheet, .slideshow') || (searchOv && !searchOv.hidden)) return;
        if (e.key === 'ArrowLeft') this.go(this.i - 1, true);
        if (e.key === 'ArrowRight') this.go(this.i + 1, true);
      });
      root.addEventListener('mouseenter', () => { this.paused = true; });
      root.addEventListener('mouseleave', () => { this.paused = false; });
      document.addEventListener('visibilitychange', () => { this.paused = document.hidden; });
      addEventListener('resize', () => this.render());
      this.set(photos);
    }
    set(photos) {
      this.photos = photos || [];
      this.i = Math.min(2, Math.max(0, this.photos.length - 1));
      const titles = this.opts.titles;
      this.stage.innerHTML = this.photos.map((p, i) => `
        <a class="c3d-card" href="${esc(p.href)}" data-i="${i}" draggable="false" aria-label="${esc(p.title)}">
          <img src="${esc(p.url)}" alt="" loading="${i < 6 ? 'eager' : 'lazy'}" draggable="false">
          ${p.caption ? `<span class="tag">${esc(p.caption.split(' · ')[0])}</span>` : ''}
          ${this.opts.captions ? `<span class="ccap">${esc(p.title)}</span>` : ''}
        </a>`).join('') + (titles ? this.photos.map((p, i) => `
        <div class="c3d-title" data-t="${i}" aria-hidden="true">
          <h2>${esc(p.big || p.title)}</h2><div class="rule"></div><p>${esc(p.line || '')}</p>
          <a href="${esc(p.href)}" tabindex="-1">Open memory →</a>
        </div>`).join('') : '');
      this.cards = [...this.stage.querySelectorAll('.c3d-card')];
      this.titles = [...this.stage.querySelectorAll('.c3d-title')];
      this.cards.forEach((c, i) => c.addEventListener('click', e => {
        if (this.swiped) { this.swiped = false; e.preventDefault(); return; }
        if (i !== this.i) { e.preventDefault(); this.go(i, true); }
      }));
      if (this.opts.ambient) {
        this.opts.ambient.querySelectorAll('img').forEach(im => im.remove());
        this.amb = this.photos.map(p => { const im = new Image(); im.src = p.url; im.alt = ''; this.opts.ambient.prepend(im); return im; });
      }
      const dots = this.root.querySelector('.c3d-dots');
      if (dots) {
        const many = this.photos.length > 16;
        dots.innerHTML = many ? '' : this.photos.map((p, i) => `<button aria-label="Show ${esc(p.title)}" data-i="${i}"></button>`).join('');
        dots.querySelectorAll('button').forEach(b => b.onclick = () => this.go(+b.dataset.i, true));
      }
      const show = this.photos.length > 0;
      this.root.querySelectorAll('.c3d-arrow, .c3d-foot').forEach(el => el.hidden = !show);
      this.render();
      this.restart();
    }
    restart() {
      clearInterval(this.timer);
      if (this.opts.autoplay && this.photos.length > 1)
        this.timer = setInterval(() => { if (!this.paused) this.go(this.i + 1); }, this.opts.autoplay);
    }
    go(i, user) {
      const n = this.photos.length;
      if (!n) return;
      this.i = this.opts.loop === false ? Math.max(0, Math.min(n - 1, i)) : (i + n) % n;
      if (user) this.restart();
      this.render();
      this.opts.onChange?.(this.i);
    }
    render() {
      const n = this.photos.length;
      if (!n) return;
      const w = this.cards[0].offsetWidth || 260;
      const half = this.root.clientWidth / 2;
      const X = [0, w * .9, w * 1.57, w * 2.07], S = [1, .88, .76, .66], R = [0, 26, 34, 40];
      let reach = 0;
      for (let a = 1; a <= 3; a++) if (X[a] + S[a] * w * .35 <= half || (a === 1 && X[1] <= half + w * .15)) reach = a;   // phones: let one neighbour peek in
      const loop = this.opts.loop !== false && n > 2 * reach;
      this.cards.forEach((c, i) => {
        let o = i - this.i;
        if (loop) { if (o > n / 2) o -= n; if (o < -n / 2) o += n; }
        const a = Math.min(Math.abs(o), 3), s = Math.sign(o), far = Math.abs(o) > reach;
        c.classList.toggle('center', o === 0);
        c.style.transform = `translateX(${s * X[a]}px) translateZ(${-a * 60}px) rotateY(${-s * R[a]}deg) scale(${S[a]})`;
        c.style.zIndex = 20 - a;
        c.style.opacity = far ? 0 : (a === 3 ? .35 : 1);
        c.style.pointerEvents = far ? 'none' : '';
        c.style.filter = a ? `brightness(${a === 1 ? .7 : .5})` : '';
        c.tabIndex = o === 0 ? 0 : -1;
        c.setAttribute('aria-hidden', o === 0 ? 'false' : 'true');
      });
      this.titles.forEach((t, i) => { const on = i === this.i; t.style.opacity = on ? 1 : 0; t.style.transform = on ? 'none' : 'translateY(24px)'; t.querySelector('a').tabIndex = on ? 0 : -1; });
      this.amb?.forEach((im, i) => im.classList.toggle('on', i === this.i));
      this.root.querySelector('.c3d-count').textContent = String(this.i + 1).padStart(2, '0') + ' / ' + String(n).padStart(2, '0');
      const dots = this.root.querySelectorAll('.c3d-dots button');
      dots.forEach((d, i) => {
        const on = i === this.i;
        d.classList.toggle('on', on);
        d.classList.toggle('static', on && !this.opts.autoplay);
        d.innerHTML = on ? `<span style="--dur:${(this.opts.autoplay || 5000) / 1000}s"></span>` : '';
      });
      const nl = this.opts.loop === false;
      this.root.querySelector('.prev').disabled = nl && this.i === 0;
      this.root.querySelector('.next').disabled = nl && this.i === n - 1;
    }
  }

  window.VD = { esc, toast, openSheet, openSearch, Carousel3D };
})();
