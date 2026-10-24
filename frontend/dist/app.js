/* Saved, source-bound research outputs. No inference or client-side image edits. */
'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const owns = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
  const toneLabels = { original: '原片', gentle: '温和明暗', strong: '加强明暗' };
  const toneDescriptions = {
    original: '相机白平衡下的固定 RAW 基础显影。此版本未叠加配色。',
    gentle: '温和打开暗部，保留自然的明暗关系。',
    strong: '更明显地抬起暗部。请同时检查噪点、肤色和原有气氛。'
  };
  const paletteDescriptions = {
    neutral: '保留基础色彩，只比较所选明暗版本。',
    portra: '偏暖的柔和配色。请检查肤色与高光中的黄偏。',
    fuji: '较柔和的绿调配色。请检查肤色是否偏青。',
    teal: '青色暗部与暖色高光。适合逐张比较气氛。'
  };
  const paletteSubs = { neutral: 'NO COLOR LOOK', portra: 'PORTRA 400 · 70%', fuji: 'FUJI 400H · 70%', teal: 'TEAL & ORANGE · 70%' };
  let data, current, requestId = 0, toastTimer;
  const state = { photo: '', tone: 'gentle', palette: 'portra', view: 'compare', detail: false, split: 50, category: 'all' };

  function route() { return data.routeMap[state.tone]?.[state.palette]; }
  function variant() { return current.variants[route()]; }
  function recipeLabel() {
    return state.tone === 'original' ? '原片 · RAW 基础显影' : `${toneLabels[state.tone]} + ${data.palettes.find(p => p.id === state.palette).label}`;
  }
  function nativeUrl(download = false) {
    return `/native/${encodeURIComponent(current.id)}/${encodeURIComponent(route())}.png${download ? '?download=1' : ''}`;
  }
  function announce(message) {
    $('toast').textContent = message;
    $('toast').classList.add('visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $('toast').classList.remove('visible'), 2600);
  }
  function saveHash() {
    const hash = new URLSearchParams({ photo: state.photo, tone: state.tone, palette: state.palette, view: state.view, detail: state.detail ? 'crop' : 'full', split: String(state.split) });
    history.replaceState(null, '', `#${hash}`);
  }
  function readHash() {
    const h = new URLSearchParams(location.hash.slice(1));
    state.photo = data.cases.some(c => c.id === h.get('photo')) ? h.get('photo') : data.defaults.caseId;
    state.tone = data.toneModes.includes(h.get('tone')) ? h.get('tone') : data.defaults.tone;
    const proposed = h.get('palette') || data.defaults.palette;
    state.palette = owns(data.routeMap[state.tone], proposed) ? proposed : 'neutral';
    state.view = ['original', 'compare', 'result'].includes(h.get('view')) ? h.get('view') : 'compare';
    state.detail = h.get('detail') === 'crop';
    const split = Number(h.get('split') ?? 50);
    state.split = Number.isFinite(split) ? Math.min(100, Math.max(0, split)) : 50;
  }
  function setView(view) {
    state.view = view;
    $('stage').dataset.mode = view;
    document.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
    $('compareHint').textContent = view === 'compare' ? '拖动分隔线，比较同一位置' : view === 'original' ? '当前显示原片' : '当前显示所选效果';
    saveHash();
  }
  function setSplit(value) {
    state.split = Number(value);
    $('stage').style.setProperty('--split', `${state.split}%`);
    $('wipeSlider').value = String(state.split);
    $('wipeSlider').setAttribute('aria-valuetext', `${state.split}% 原片，${100 - state.split}% 当前效果`);
  }
  function photoButton(c, gallery) {
    const button = document.createElement('button');
    button.className = gallery ? 'gallery-card' : 'film-photo';
    button.dataset.photo = c.id;
    button.setAttribute('aria-pressed', String(c.id === state.photo));
    button.setAttribute('aria-label', `${c.title}，${c.categoryLabel}，${c.id}`);
    const image = document.createElement('img');
    image.src = c.variants.original.preview;
    image.alt = '';
    image.loading = 'lazy';
    image.width = c.variants.original.previewWidth;
    image.height = c.variants.original.previewHeight;
    button.append(image);
    const title = document.createElement(gallery ? 'h3' : 'span');
    title.textContent = c.title;
    button.append(title);
    if (gallery) {
      const meta = document.createElement('p');
      meta.textContent = `${c.categoryLabel} · ${c.id.replace('raw-', '').toUpperCase()}`;
      button.append(meta);
    }
    button.addEventListener('click', () => {
      state.photo = c.id;
      if (gallery) {
        state.category = 'all';
        $('sceneFilter').value = 'all';
        $('galleryDialog').close();
      }
      render();
    });
    return button;
  }
  function renderPhotos() {
    const filtered = data.cases.filter(c => state.category === 'all' || c.category === state.category);
    const scroll = $('filmstrip').scrollLeft;
    $('filmstrip').replaceChildren(...filtered.map(c => photoButton(c, false)));
    $('filmstrip').scrollLeft = scroll;
    const selected = $('filmstrip').querySelector('[aria-pressed="true"]');
    if (selected) {
      if (selected.offsetLeft < $('filmstrip').scrollLeft) $('filmstrip').scrollLeft = selected.offsetLeft;
      else if (selected.offsetLeft + selected.offsetWidth > $('filmstrip').scrollLeft + $('filmstrip').clientWidth) $('filmstrip').scrollLeft = selected.offsetLeft + selected.offsetWidth - $('filmstrip').clientWidth;
    }
    $('filteredCount').textContent = `${filtered.length} / ${data.cases.length}`;
    $('galleryGrid').replaceChildren(...data.cases.map(c => photoButton(c, true)));
  }
  function renderPalettes() {
    const cards = data.palettes.map(p => {
      const button = document.createElement('button');
      const supported = Boolean(data.routeMap[state.tone][p.id]);
      button.className = 'palette-card';
      button.dataset.palette = p.id;
      button.disabled = !supported;
      button.setAttribute('aria-pressed', String(state.palette === p.id));
      button.setAttribute('aria-label', `${p.label}${supported ? '' : '，请先选择温和或加强明暗'}`);
      const image = document.createElement('img');
      image.src = current.variants[supported ? data.routeMap[state.tone][p.id] : 'original'].preview;
      image.alt = '';
      image.loading = 'lazy';
      button.append(image);
      const name = document.createElement('span'); name.className = 'palette-name'; name.textContent = p.label;
      const sub = document.createElement('span'); sub.className = 'palette-sub'; sub.textContent = supported ? paletteSubs[p.id] : '需先选择明暗';
      const check = document.createElement('span'); check.className = 'palette-check'; check.setAttribute('aria-hidden', 'true'); check.textContent = '✓';
      button.append(name, sub, check);
      button.addEventListener('click', () => { state.palette = p.id; render(); });
      return button;
    });
    $('paletteGrid').replaceChildren(...cards);
    $('paletteStrength').textContent = state.palette === 'neutral' ? '未叠加配色' : '保存强度 70%';
    $('paletteDescription').textContent = paletteDescriptions[state.palette];
  }
  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error(`图片读取失败：${src}`));
      image.src = src;
    });
  }
  async function renderImages() {
    const request = ++requestId;
    const v = variant(), original = current.variants.original;
    const kind = state.detail ? 'crop' : 'preview';
    $('stage').setAttribute('aria-busy', 'true');
    $('imageStatus').hidden = false;
    $('imageStatus').textContent = '正在读取保存的实图';
    try {
      const [before, after] = await Promise.all([loadImage(original[kind]), loadImage(v[kind])]);
      if (request !== requestId) return;
      $('beforeImage').src = before.src;
      $('afterImage').src = after.src;
      $('beforeImage').alt = `${current.title}：相机白平衡下的固定 RAW 基础显影${state.detail ? '，原生512像素局部' : ''}`;
      $('afterImage').alt = `${current.title}：${recipeLabel()}${state.detail ? '，同一位置的原生512像素局部' : ''}`;
      $('imageStatus').hidden = true;
      $('stage').setAttribute('aria-busy', 'false');
    } catch (error) {
      if (request !== requestId) return;
      $('imageStatus').textContent = '这张保存图片暂时无法读取。请重新选择照片或刷新页面。';
      $('stage').setAttribute('aria-busy', 'false');
      console.error(error);
    }
  }
  function renderExports() {
    const v = variant();
    $('exportRecipe').textContent = `${current.title} · ${recipeLabel()}`;
    $('previewDownload').href = `${v.preview}?download=1`;
    $('previewDownload').download = `shotsense-${current.id}-${route()}-preview.jpg`;
    $('previewExportSize').textContent = `${v.previewWidth} × ${v.previewHeight} · 已保存的有损预览`;
    $('nativeDownload').href = nativeUrl(true);
    $('nativeDownload').download = `shotsense-${current.id}-${route()}.png`;
    $('nativeExportSize').textContent = `${v.nativeWidth} × ${v.nativeHeight} · 完整输出 PNG`;
    $('nativeOpen').href = nativeUrl();
  }
  function render() {
    const focused = document.activeElement;
    const restoreFocus = focused?.matches('.palette-card') ? `[data-palette="${focused.dataset.palette}"]` : focused?.matches('.film-photo') ? `.film-photo[data-photo="${focused.dataset.photo}"]` : null;
    current = data.cases.find(c => c.id === state.photo);
    if (!current?.variants[route()]) throw new Error('此保存路线不存在');
    const v = variant();
    $('photoTitle').textContent = current.title;
    $('photoCategory').textContent = current.categoryLabel;
    $('photoIdentity').textContent = `${current.id.replace('raw-', '').toUpperCase()} · 固定 RAW 基础显影`;
    $('toneDescription').textContent = toneDescriptions[state.tone];
    document.querySelectorAll('[data-tone]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.tone === state.tone)));
    $('currentRecipe').textContent = recipeLabel();
    $('afterCorner').textContent = state.tone === 'original' ? '原片 · 未修改' : recipeLabel();
    $('caseNote').textContent = current.notes.join(' ');
    $('nativeSize').textContent = `${v.nativeWidth} × ${v.nativeHeight}`;
    $('cameraName').textContent = current.camera || '未记录';
    $('sourceId').textContent = current.id.toUpperCase();
    $('photoCredit').textContent = `${current.credit}。仅限研究比较；来源与许可见使用说明。`;
    $('stage').classList.toggle('detail', state.detail);
    $('cropHelp').hidden = !state.detail;
    $('fullButton').setAttribute('aria-pressed', String(!state.detail));
    $('cropButton').setAttribute('aria-pressed', String(state.detail));
    $('displaySize').textContent = state.detail ? '512 × 512 · 原生局部' : `${v.previewWidth} × ${v.previewHeight} 预览`;
    $('exportButton').disabled = false;
    renderPalettes(); renderPhotos(); renderExports();
    setView(state.view); setSplit(state.split);
    renderImages();
    if (restoreFocus) document.querySelector(restoreFocus)?.focus({ preventScroll: true });
  }
  function openDialog(id) { $(id).showModal(); }
  function bind() {
    document.querySelectorAll('a[href="#workspace"]').forEach(a => a.addEventListener('click', event => {
      event.preventDefault();
      $('workspace').focus();
      $('workspace').scrollIntoView({ block: 'start' });
    }));
    document.querySelectorAll('[data-tone]').forEach(b => b.addEventListener('click', () => {
      state.tone = b.dataset.tone;
      if (!owns(data.routeMap[state.tone], state.palette)) state.palette = 'neutral';
      render();
    }));
    document.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
    $('wipeSlider').addEventListener('input', e => setSplit(e.target.value));
    $('wipeSlider').addEventListener('change', saveHash);
    $('fullButton').addEventListener('click', () => { state.detail = false; render(); });
    $('cropButton').addEventListener('click', () => { state.detail = true; render(); });
    $('sceneFilter').addEventListener('change', e => {
      state.category = e.target.value;
      const filtered = data.cases.filter(c => state.category === 'all' || c.category === state.category);
      if (!filtered.some(c => c.id === state.photo) && filtered.length) state.photo = filtered[0].id;
      render();
    });
    ['galleryNav', 'allCasesButton'].forEach(id => $(id).addEventListener('click', () => openDialog('galleryDialog')));
    ['helpNav', 'aboutButton', 'sourceButton'].forEach(id => $(id).addEventListener('click', () => openDialog('aboutDialog')));
    $('exportButton').addEventListener('click', () => openDialog('exportDialog'));
    $('studioNav').addEventListener('click', () => $('workspace').focus());
    $('zoomButton').addEventListener('click', () => {
      $('zoomTitle').textContent = current.title;
      $('zoomOriginal').src = current.variants.original.preview;
      $('zoomResult').src = variant().preview;
      $('zoomRecipe').textContent = recipeLabel();
      openDialog('zoomDialog');
    });
    document.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', () => $(b.dataset.close).close()));
    document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('click', e => { if (e.target === dialog) { const r = dialog.getBoundingClientRect(); if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close(); } }));
    ['previewDownload', 'nativeDownload'].forEach(id => $(id).addEventListener('click', () => announce('正在打开已保存的结果文件')));
    window.addEventListener('hashchange', () => { readHash(); state.category = 'all'; $('sceneFilter').value = 'all'; render(); });
  }
  async function init() {
    try {
      const response = await fetch('data.json');
      if (!response.ok) throw new Error(`清单读取失败 (${response.status})`);
      data = await response.json();
      if (data.cases?.length !== 12 || !data.routeMap || data.automaticSelection !== false) throw new Error('保存结果清单不完整');
      readHash();
      $('datasetCount').textContent = `${data.cases.length} 张真实照片 · 9 个保存版本 / 张`;
      const categories = [...new Map(data.cases.map(c => [c.category, c.categoryLabel])).entries()];
      categories.forEach(([id, label]) => { const option = document.createElement('option'); option.value = id; option.textContent = label; $('sceneFilter').append(option); });
      data.docLinks.forEach(link => { const a = document.createElement('a'); a.href = link.href; a.textContent = `${link.label} ↗`; a.target = '_blank'; a.rel = 'noopener'; $('licenseLinks').append(a); });
      bind(); render();
    } catch (error) {
      $('photoTitle').textContent = '实图暂时无法读取';
      $('imageStatus').textContent = '请通过本地预览服务打开此页面，并检查 data.json 和图片文件是否完整。';
      $('datasetCount').textContent = '实图清单读取失败';
      console.error(error);
    }
  }
  init();
})();
