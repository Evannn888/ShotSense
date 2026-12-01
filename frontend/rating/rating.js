'use strict';
// Blind A/B rating page. The spec only knows sides (left/right); which version is where lives in the
// bundle's separate key file, so nothing on this page can reveal version names.
(() => {
  const spec = window.RATING_SPEC;
  const $ = (id) => document.getElementById(id);
  if (!spec || !Array.isArray(spec.items) || !spec.items.length) {
    document.querySelector('main').textContent = '没有找到评分清单（spec.js）。请用对比包生成脚本重新生成。';
    return;
  }
  const storageKey = `shotsense-rating:${spec.bundle_id}`;
  const total = spec.items.length;
  let state = load();
  let index = firstUnrated();
  let shownAt = performance.now();
  let zoomSide = null;

  function load() {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) || 'null');
      if (saved && saved.bundle_id === spec.bundle_id && saved.ratings) return saved;
    } catch (error) {
      console.warn('Saved ratings could not be read; starting fresh.', error);
    }
    return { bundle_id: spec.bundle_id, started_at: new Date().toISOString(), ratings: {} };
  }

  function save() {
    try {
      localStorage.setItem(storageKey, JSON.stringify(state));
    } catch (error) {
      alert('浏览器无法保存评分，请先导出已有结果。');
    }
  }

  const ratedCount = () => spec.items.filter((item) => state.ratings[item.id]).length;

  function firstUnrated() {
    const found = spec.items.findIndex((item) => !state.ratings[item.id]);
    return found < 0 ? 0 : found;
  }

  function render() {
    const item = spec.items[index];
    const rating = state.ratings[item.id];
    $('left').src = item.left;
    $('right').src = item.right;
    $('counter').textContent = `第 ${index + 1} / ${total} 张`;
    $('progress').textContent = `已评 ${ratedCount()} 张`;
    $('progressBar').style.width = `${(100 * ratedCount()) / total}%`;
    $('severeLeft').checked = Boolean(rating && rating.severe_left);
    $('severeRight').checked = Boolean(rating && rating.severe_right);
    $('reason').value = rating ? rating.reason : '';
    for (const choice of ['left', 'same', 'right']) {
      $(`choose-${choice}`).setAttribute('aria-pressed', String(Boolean(rating && rating.choice === choice)));
    }
    $('prev').disabled = index === 0;
    $('next').disabled = index === total - 1 || !rating;
    $('done').hidden = ratedCount() !== total;
    shownAt = performance.now();
    for (const next of spec.items.slice(index + 1, index + 2)) {
      new Image().src = next.left;
      new Image().src = next.right;
    }
  }

  function choose(choice) {
    const item = spec.items[index];
    const previous = state.ratings[item.id];
    const seconds = Math.round((performance.now() - shownAt) / 100) / 10;
    state.ratings[item.id] = {
      item_id: item.id,
      left: item.left,
      right: item.right,
      choice,
      severe_left: $('severeLeft').checked,
      severe_right: $('severeRight').checked,
      reason: $('reason').value.trim().slice(0, 300),
      rated_at: new Date().toISOString(),
      seconds_on_item: Math.round(((previous ? previous.seconds_on_item : 0) + seconds) * 10) / 10,
      revisions: previous ? previous.revisions + 1 : 0,
    };
    save();
    if (index < total - 1) index += 1;
    render();
    if (ratedCount() === total) $('exportDone').focus();
  }

  // Flags and reasons edited after choosing still belong to the saved rating.
  function syncExtras() {
    const rating = state.ratings[spec.items[index].id];
    if (!rating) return;
    rating.severe_left = $('severeLeft').checked;
    rating.severe_right = $('severeRight').checked;
    rating.reason = $('reason').value.trim().slice(0, 300);
    save();
  }

  function go(step) {
    const target = index + step;
    if (target < 0 || target >= total || (step > 0 && !state.ratings[spec.items[index].id])) return;
    index = target;
    render();
  }

  function exportResults() {
    const exportedAt = new Date().toISOString();
    const payload = {
      schema: 'shotsense-rating-v1',
      bundle_id: spec.bundle_id,
      spec_sha256: spec.spec_sha256,
      started_at: state.started_at,
      exported_at: exportedAt,
      items_total: total,
      items_rated: ratedCount(),
      ratings: spec.items.map((item) => state.ratings[item.id]).filter(Boolean),
    };
    const blob = new Blob([`${JSON.stringify(payload, null, 2)}\n`], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `ratings-${spec.bundle_id}-${exportedAt.replace(/[:.]/g, '-')}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  }

  function reset() {
    if (!confirm('清空这个对比包的全部评分？此操作不能撤销，建议先导出。')) return;
    localStorage.removeItem(storageKey);
    state = load();
    index = 0;
    render();
  }

  function openZoom(side) {
    zoomSide = side;
    $('zoomImage').src = spec.items[index][side];
    $('zoomImage').alt = side === 'left' ? '左边的版本（放大）' : '右边的版本（放大）';
    $('zoomLabel').textContent = side === 'left' ? '左' : '右';
    $('zoom').hidden = false;
    $('zoomClose').focus();
  }

  function closeZoom() {
    $('zoom').hidden = true;
    $(zoomSide === 'right' ? 'rightButton' : 'leftButton').focus();
    zoomSide = null;
  }

  $('choose-left').addEventListener('click', () => choose('left'));
  $('choose-same').addEventListener('click', () => choose('same'));
  $('choose-right').addEventListener('click', () => choose('right'));
  $('prev').addEventListener('click', () => go(-1));
  $('next').addEventListener('click', () => go(1));
  $('severeLeft').addEventListener('change', syncExtras);
  $('severeRight').addEventListener('change', syncExtras);
  $('reason').addEventListener('change', syncExtras);
  $('export').addEventListener('click', exportResults);
  $('exportDone').addEventListener('click', exportResults);
  $('reset').addEventListener('click', reset);
  $('leftButton').addEventListener('click', () => openZoom('left'));
  $('rightButton').addEventListener('click', () => openZoom('right'));
  $('zoomFlip').addEventListener('click', () => openZoom(zoomSide === 'left' ? 'right' : 'left'));
  $('zoomClose').addEventListener('click', closeZoom);

  document.addEventListener('keydown', (event) => {
    if (!$('zoom').hidden) {
      if (event.key === 'Escape') closeZoom();
      else if ([' ', 'ArrowLeft', 'ArrowRight'].includes(event.key)) openZoom(zoomSide === 'left' ? 'right' : 'left');
      else return;
      event.preventDefault();
      return;
    }
    if (event.target === $('reason') || event.altKey || event.ctrlKey || event.metaKey) return;
    const actions = { 1: () => choose('left'), 2: () => choose('same'), 3: () => choose('right'),
      ArrowLeft: () => go(-1), ArrowRight: () => go(1) };
    if (actions[event.key]) {
      event.preventDefault();
      actions[event.key]();
    }
  });

  if (spec.title) {
    $('title').textContent = spec.title;
    document.title = `ShotSense · ${spec.title}`;
  }
  render();
})();
